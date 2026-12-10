#include "audio_ainr_nn.h"

#include <math.h>
#include <string.h>

/* 对称 int8 量化范围（与 Python QMAX 一致）。 */
#define AINR_QMAX 127

static inline int audio_clamp_q(int v) {
    if (v > AINR_QMAX) return AINR_QMAX;
    if (v < -AINR_QMAX) return -AINR_QMAX;
    return v;
}

/* 实现见头文件：int8 卷积 + 频率上采样 + requant + LUT 激活。 */
void audio_ainr_conv2d_i8(const int8_t *x, int H, int W, const AudioAinrConv *L, int8_t *y) {
    const int M = L->cout, C = L->cin, KH = L->kh, KW = L->kw;
    const int pad_h = L->pad_h, pad_w = L->pad_w;
    const int sh = L->stride_h, sw = L->stride_w;
    const int up = L->up;
    const int Hin = up ? H * 2 : H;
    const int Hout = (Hin + 2 * pad_h - KH) / sh + 1;
    const int Wout = (W + 2 * pad_w - KW) / sw + 1;
    const float mult = L->mult;
    const int8_t *lut = L->lut;
    int idx;
#pragma omp parallel for schedule(static)
    for (idx = 0; idx < M * Hout; ++idx) {
        const int m = idx / Hout;
        const int oh = idx % Hout;
        const int8_t *wm = L->w + (size_t)m * C * KH * KW;
        int8_t *ym = y + ((size_t)m * Hout + oh) * Wout;
        for (int ow = 0; ow < Wout; ++ow) {
            int32_t acc = L->bias[m];
            for (int c = 0; c < C; ++c) {
                const int8_t *xc = x + (size_t)c * H * W;
                const int8_t *wc = wm + (size_t)c * KH * KW;
                for (int kh = 0; kh < KH; ++kh) {
                    int r = oh * sh - pad_h + kh;
                    int ih;
                    if (up) {
                        if (r < 0 || r >= Hin) continue;
                        ih = r >> 1;
                    } else {
                        if (r < 0 || r >= H) continue;
                        ih = r;
                    }
                    const int8_t *row = xc + (size_t)ih * W;
                    for (int kw = 0; kw < KW; ++kw) {
                        int iw = ow * sw - pad_w + kw;
                        if (iw < 0 || iw >= W) continue;
                        acc += (int32_t)row[iw] * (int32_t)wc[kh * KW + kw];
                    }
                }
            }
            int q = audio_clamp_q((int)lrintf((float)acc * mult));
            ym[ow] = lut[q + 128];
        }
    }
}

/* 实现见头文件：int8 全连接。 */
void audio_ainr_linear_i8(const int8_t *x, const AudioAinrLinear *L, int8_t *y) {
    const int M = L->cout, C = L->cin;
    const float mult = L->mult;
    for (int j = 0; j < M; ++j) {
        int32_t acc = L->bias[j];
        const int8_t *wj = L->w + (size_t)j * C;
        for (int k = 0; k < C; ++k) acc += (int32_t)wj[k] * (int32_t)x[k];
        y[j] = (int8_t)audio_clamp_q((int)lrintf((float)acc * mult));
    }
}

/* 实现见头文件：GRU 单元（线性 + sigmoid/tanh LUT + 逐元素组合）。 */
void audio_ainr_gru_cell(const int8_t *x, int8_t *h, const AudioAinrGRU *G,
                         int8_t *zbuf, int8_t *rbuf, int8_t *rh, int8_t *n, int8_t *cat) {
    const int Hd = G->hidden, Cin = G->cin, Cat = Cin + Hd;
    memcpy(cat, x, (size_t)Cin);
    memcpy(cat + Cin, h, (size_t)Hd);

    /* z, r = sigmoid(Wzr * [x, h]) */
    for (int j = 0; j < 2 * Hd; ++j) {
        int32_t acc = G->bzr[j];
        const int8_t *wj = G->wzr + (size_t)j * Cat;
        for (int k = 0; k < Cat; ++k) acc += (int32_t)wj[k] * (int32_t)cat[k];
        int q = audio_clamp_q((int)lrintf((float)acc * G->mult_zr));
        int8_t g = G->lut_sig[q + 128];
        if (j < Hd) zbuf[j] = g;
        else rbuf[j - Hd] = g;
    }

    /* rh = quant(r * h, s_g) */
    for (int j = 0; j < Hd; ++j) {
        rh[j] = (int8_t)audio_clamp_q(
            (int)lrintf((float)rbuf[j] * (float)h[j] * G->s_gate));
    }

    memcpy(cat + Cin, rh, (size_t)Hd);

    /* n = tanh(Wn * [x, rh]) */
    for (int j = 0; j < Hd; ++j) {
        int32_t acc = G->bn[j];
        const int8_t *wj = G->wn + (size_t)j * Cat;
        for (int k = 0; k < Cat; ++k) acc += (int32_t)wj[k] * (int32_t)cat[k];
        int q = audio_clamp_q((int)lrintf((float)acc * G->mult_n));
        n[j] = G->lut_tanh[q + 128];
    }

    /* h = (1 - z) * n + z * h */
    for (int j = 0; j < Hd; ++j) {
        float zg = (float)zbuf[j] * G->s_gate;
        float v = (1.0f - zg) * ((float)n[j] * G->n_scale) + zg * (float)h[j];
        h[j] = (int8_t)audio_clamp_q((int)lrintf(v));
    }
}
