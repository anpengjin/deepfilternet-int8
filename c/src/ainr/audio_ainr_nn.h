#ifndef AUDIO_AINR_NN_H
#define AUDIO_AINR_NN_H

/* 统一前缀：audio_ + 模块前缀(ainr_)
 * DeepFilterNet int8 算子：卷积、线性层、分组 GRU 单元。
 *
 * 数据布局：特征图 [C][H][W]（通道优先，H 频率，W 时间），权重 [cout][cin][KH][KW]，
 *           与 Python 导出端 numpy 布局一一对应。
 * 量化约定：int32 累加 -> (float)acc * mult -> lrintf（四舍六入）-> clamp -> LUT。
 * 内存模型：算子不分配内存，输入/输出缓冲区由调用方提供。 */

#include <stdint.h>

typedef struct {
    int cout, cin, kh, kw;      /* 输出/输入通道、卷积核高/宽 */
    int pad_h, pad_w;           /* 频率/时间方向 padding */
    int stride_h, stride_w;     /* 频率/时间方向 stride */
    int up;                     /* 1：频率方向先最近邻上采样 2 倍 */
    int act_lut;                /* 激活 LUT 编号（仅调试用） */
    float sw;                   /* per-tensor 权重 scale */
    float s_in, s_q, s_out;     /* 输入 / 激活前 / 激活后 scale */
    float mult;                 /* 预计算 = sw * s_in / s_q */
    int8_t *w;                  /* 权重 [cout][cin][kh][kw] */
    int32_t *bias;              /* int32 偏置 [cout] */
    const int8_t *lut;          /* 激活查找表 [256]，索引 = q + 128 */
} AudioAinrConv;

typedef struct {
    int cout, cin;
    float sw, s_in, s_out;
    float mult;                 /* = sw * s_in / s_out */
    int8_t *w;                  /* [cout][cin] */
    int32_t *bias;              /* [cout] */
} AudioAinrLinear;

typedef struct {
    int cin, hidden;
    float sw_zr, sw_n;
    float s_g, s_zr, s_gate, s_npre, s_n;
    float mult_zr, mult_n, n_scale; /* sw_zr*s_g/s_zr, sw_n*s_g/s_npre, s_n/s_g */
    int8_t *wzr;                /* [2*hidden][cin+hidden] */
    int32_t *bzr;               /* [2*hidden] */
    int8_t *wn;                 /* [hidden][cin+hidden] */
    int32_t *bn;                /* [hidden] */
    const int8_t *lut_sig;      /* sigmoid LUT [256] */
    const int8_t *lut_tanh;     /* tanh LUT [256] */
} AudioAinrGRU;

/* int8 二维卷积（支持 stride 与频率上采样，激活用 LUT）。
 * 参数：input 输入 [cin][height][width]；height/width 输入高/宽；
 *       layer 层参数；output 输出 [cout][Hout][Wout]。
 * 返回：无。 */
void audio_ainr_conv2d_i8(const int8_t *input, int height, int width,
                          const AudioAinrConv *layer, int8_t *output);

/* int8 全连接（无激活），主要用于深度滤波系数头。
 * 参数：input 输入 [cin]；layer 层参数；output 输出 [cout]。 */
void audio_ainr_linear_i8(const int8_t *input, const AudioAinrLinear *layer, int8_t *output);

/* 单组单层 GRU 单元：input [cin]、state [hidden]（原地更新）。
 * 参数：zbuf/rbuf/rh/nbuf 各 [hidden]，catbuf [cin+hidden]，均为调用方提供的临时区。 */
void audio_ainr_gru_cell(const int8_t *input, int8_t *state, const AudioAinrGRU *gru,
                         int8_t *zbuf, int8_t *rbuf, int8_t *rh, int8_t *nbuf,
                         int8_t *catbuf);

#endif
