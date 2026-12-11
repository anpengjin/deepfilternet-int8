#ifndef AUDIO_FFT_STFT_H
#define AUDIO_FFT_STFT_H

/* 统一前缀：audio_ + 模块前缀(fft_)
 * 流式 STFT/iSTFT 前端。分析/合成都以 hop 为粒度推进，常驻内存与音频时长无关。
 *
 * 与离线 torch.stft(center=True, pad_mode='reflect') 的等价关系：
 *   - 调用方在送入正式信号前，先喂入「首部反射」：in[pad], in[pad-1], ..., in[1]；
 *   - 正式信号之后，再喂入「尾部反射」：in[n-2], in[n-3], ..., in[n-1-pad]；
 *   - 这样分析窗看到的序列与离线反射填充完全一致，帧号 t 对应离线第 t 帧。
 *
 * 内存模型：
 *   - window/inring/ola/env 四块常驻缓冲在 init 时从内存池分配（4*n_fft）；
 *   - 逐帧 FFT 使用的 re/im 由调用方 scratch 提供（2*n_fft float）。 */

#include "audio_common.h"
#include "audio_mem.h"

typedef struct {
    int n_fft;     /* FFT 点数，必须为 2 的幂 */
    int hop;       /* 帧移 */
    int n_freq;    /* 频点数 = n_fft/2 + 1 */
    int pad;       /* 半窗长 = n_fft/2（反射填充长度） */
    float *window; /* 周期 hann 窗 [n_fft] */
    float *inring; /* 输入环形缓冲 [n_fft] */
    float *ola;    /* 合成叠加缓冲 [n_fft] */
    float *env;    /* 叠加窗能量 [n_fft] */
    long long fed;      /* 已喂入样本总数 */
    long long frame_idx;/* 下一帧号 */
    long long emitted;  /* 已输出样本数（反射填充后的坐标） */
} AudioStft;

/* 计算常驻内存字节数；参数非法返回 -1。 */
int audio_stft_get_size(int n_fft, int hop, size_t *bytes);

/* 计算逐帧临时区字节数（re/im 各 n_fft 个 float）。 */
int audio_stft_get_scratch_size(int n_fft, size_t *bytes);

/* 在内存池上初始化：分配环形缓冲并生成 hann 窗。 */
int audio_stft_init(AudioStft *st, int n_fft, int hop, AudioArena *arena);

/* 清空状态（不释放内存池）。 */
void audio_stft_deinit(AudioStft *st);

/* 复位流式会话（清空环形缓冲与计数）。 */
void audio_stft_reset(AudioStft *st);

/* 喂入 n 个样本，产出所有已凑满的帧到 common 谱环。
 * 参数：st 已初始化；common 提供谱环与容量；scratch 临时区；in 输入样本；n 样本数。
 * 返回：0 成功；参数非法或谱环容量不足返回 -1。 */
int audio_stft_analyze(AudioStft *st, AudioCommon *c, float *scratch,
                       const float *in, int n);

/* 合成一帧：out_re/out_im 为该帧降噪后复数谱 [n_freq]，frame 为绝对帧号。
 * 合成后把已完成的 hop 个样本写入 out（按 p-pad 映射，越界自动跳过）。
 * 返回：0 成功；参数非法返回 -1。 */
int audio_stft_synthesize_frame(AudioStft *st, AudioCommon *c, float *scratch,
                                const float *out_re, const float *out_im,
                                long long frame, float *out, int n_out);

/* 冲刷尾部：把所有剩余样本输出到 out，直到凑满 n_out 个有效样本。 */
int audio_stft_flush(AudioStft *st, float *out, int n_out);

#endif
