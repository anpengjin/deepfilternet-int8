#include "audio_ainr_nn.h"

#include <math.h>
#include <string.h>

/* 对称 int8 量化范围（与 Python QMAX 一致）。 */
#define AINR_QMAX 127

static inline int audio_clamp_q(int value) {
    if (value > AINR_QMAX) return AINR_QMAX;
    if (value < -AINR_QMAX) return -AINR_QMAX;
    return value;
}

/* 实现见头文件：int8 卷积 + 频率上采样 + requant + LUT 激活。 */
void audio_ainr_conv2d_i8(const int8_t *input, int height, int width,
                          const AudioAinrConv *layer, int8_t *output) {
    const int out_ch = layer->cout, in_ch = layer->cin;
    const int kernel_h = layer->kh, kernel_w = layer->kw;
    const int pad_h = layer->pad_h, pad_w = layer->pad_w;
    const int stride_h = layer->stride_h, stride_w = layer->stride_w;
    const int up = layer->up;
    const int height_in = up ? height * 2 : height;
    const int height_out = (height_in + 2 * pad_h - kernel_h) / stride_h + 1;
    const int width_out = (width + 2 * pad_w - kernel_w) / stride_w + 1;
    const float mult = layer->mult;
    const int8_t *lut = layer->lut;
    int idx;
#pragma omp parallel for schedule(static)
    for (idx = 0; idx < out_ch * height_out; ++idx) {
        const int oc = idx / height_out;
        const int oh = idx % height_out;
        const int8_t *weight_row = layer->w + (size_t)oc * in_ch * kernel_h * kernel_w;
        int8_t *out_row = output + ((size_t)oc * height_out + oh) * width_out;
        for (int ow = 0; ow < width_out; ++ow) {
            int32_t acc = layer->bias[oc];
            for (int ic = 0; ic < in_ch; ++ic) {
                const int8_t *in_plane = input + (size_t)ic * height * width;
                const int8_t *weight_plane = weight_row + (size_t)ic * kernel_h * kernel_w;
                for (int kh = 0; kh < kernel_h; ++kh) {
                    int row_idx = oh * stride_h - pad_h + kh;
                    int ih;
                    if (up) {
                        if (row_idx < 0 || row_idx >= height_in) continue;
                        ih = row_idx >> 1;
                    } else {
                        if (row_idx < 0 || row_idx >= height) continue;
                        ih = row_idx;
                    }
                    const int8_t *in_row = in_plane + (size_t)ih * width;
                    for (int kw = 0; kw < kernel_w; ++kw) {
                        int col_idx = ow * stride_w - pad_w + kw;
                        if (col_idx < 0 || col_idx >= width) continue;
                        acc += (int32_t)in_row[col_idx] *
                               (int32_t)weight_plane[kh * kernel_w + kw];
                    }
                }
            }
            const int q = audio_clamp_q((int)lrintf((float)acc * mult));
            out_row[ow] = lut[q + 128];
        }
    }
}

/* 实现见头文件：int8 全连接。 */
void audio_ainr_linear_i8(const int8_t *input, const AudioAinrLinear *layer, int8_t *output) {
    const int out_ch = layer->cout, in_ch = layer->cin;
    const float mult = layer->mult;
    for (int j = 0; j < out_ch; ++j) {
        int32_t acc = layer->bias[j];
        const int8_t *weight_row = layer->w + (size_t)j * in_ch;
        for (int k = 0; k < in_ch; ++k) acc += (int32_t)weight_row[k] * (int32_t)input[k];
        output[j] = (int8_t)audio_clamp_q((int)lrintf((float)acc * mult));
    }
}

/* 实现见头文件：GRU 单元（线性 + sigmoid/tanh LUT + 逐元素组合）。 */
void audio_ainr_gru_cell(const int8_t *input, int8_t *state, const AudioAinrGRU *gru,
                         int8_t *zbuf, int8_t *rbuf, int8_t *rh, int8_t *nbuf,
                         int8_t *catbuf) {
    const int hidden = gru->hidden, in_ch = gru->cin, cat_ch = in_ch + hidden;
    memcpy(catbuf, input, (size_t)in_ch);
    memcpy(catbuf + in_ch, state, (size_t)hidden);

    /* z, r = sigmoid(Wzr * [x, h]) */
    for (int j = 0; j < 2 * hidden; ++j) {
        int32_t acc = gru->bzr[j];
        const int8_t *weight_row = gru->wzr + (size_t)j * cat_ch;
        for (int k = 0; k < cat_ch; ++k) acc += (int32_t)weight_row[k] * (int32_t)catbuf[k];
        const int q = audio_clamp_q((int)lrintf((float)acc * gru->mult_zr));
        const int8_t gate = gru->lut_sig[q + 128];
        if (j < hidden) zbuf[j] = gate;
        else rbuf[j - hidden] = gate;
    }

    /* rh = quant(r * h, s_g) */
    for (int j = 0; j < hidden; ++j) {
        rh[j] = (int8_t)audio_clamp_q(
            (int)lrintf((float)rbuf[j] * (float)state[j] * gru->s_gate));
    }

    memcpy(catbuf + in_ch, rh, (size_t)hidden);

    /* n = tanh(Wn * [x, rh]) */
    for (int j = 0; j < hidden; ++j) {
        int32_t acc = gru->bn[j];
        const int8_t *weight_row = gru->wn + (size_t)j * cat_ch;
        for (int k = 0; k < cat_ch; ++k) acc += (int32_t)weight_row[k] * (int32_t)catbuf[k];
        const int q = audio_clamp_q((int)lrintf((float)acc * gru->mult_n));
        nbuf[j] = gru->lut_tanh[q + 128];
    }

    /* h = (1 - z) * n + z * h */
    for (int j = 0; j < hidden; ++j) {
        const float gate = (float)zbuf[j] * gru->s_gate;
        const float value = (1.0f - gate) * ((float)nbuf[j] * gru->n_scale) +
                            gate * (float)state[j];
        state[j] = (int8_t)audio_clamp_q((int)lrintf(value));
    }
}
