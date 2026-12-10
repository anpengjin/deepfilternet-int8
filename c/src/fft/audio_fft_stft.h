#ifndef AUDIO_FFT_STFT_H
#define AUDIO_FFT_STFT_H

/* 统一前缀：audio_ + 模块前缀(fft_)
 * STFT/iSTFT 前端。参数与 Python 端 torch.stft(center=True, pad_mode='reflect') 对齐。
 *
 * 内存模型：
 *   - audio_stft_init 只把常驻数据（hann 窗）分配到内存池；
 *   - 每次分析/合成所需的时域缓存、FFT 缓存由调用方传入的 scratch 提供，
 *     大小见 audio_stft_get_scratch_size，模块内部按固定布局切分；
 *   - 分析阶段与合成阶段的临时区在时间上不重叠，因此共用同一块 scratch。 */

#include "audio_common.h"
#include "audio_mem.h"

typedef struct {
    int n_fft;       /* FFT 点数，必须为 2 的幂 */
    int hop;         /* 帧移 */
    int n_freq;      /* 频点数 = n_fft/2 + 1 */
    int max_samples; /* 单次处理允许的最大采样点数 */
    float *window;   /* 周期 hann 窗 [n_fft]，常驻内存池 */
} AudioStft;

/* 计算以 (n_fft, hop, max_samples) 初始化 AudioStft 所需的内存池字节数（常驻部分）。
 * 参数：n_fft/hop 见结构体；max_samples 为单次处理最大采样点数。
 * 返回：0 成功，*bytes 写入所需字节数（>= 16）；参数非法返回 -1。 */
int audio_stft_get_size(int n_fft, int hop, int max_samples, size_t *bytes);

/* 计算分析与合成所需的临时工作区字节数（由调用方分配并传入 scratch）。
 * 返回：0 成功写入 *bytes；参数非法返回 -1。 */
int audio_stft_get_scratch_size(int n_fft, int hop, int max_samples, size_t *bytes);

/* 在内存池上初始化 STFT 前端：分配并生成周期 hann 窗。
 * 参数：st 为调用方提供的结构体（可位于栈/内存池）；arena 为已初始化的内存池。
 * 返回：0 成功；参数非法或内存不足返回 -1。失败后无需调用 deinit，直接回收整池即可。 */
int audio_stft_init(AudioStft *st, int n_fft, int hop, int max_samples, AudioArena *arena);

/* 释放 STFT 句柄状态。由于内存来自共享内存池，这里只清空指针，不 free。
 * 参数：st 可为 NULL。 */
void audio_stft_deinit(AudioStft *st);

/* 计算给定采样点数对应的帧数：T = 1 + n_samples/hop（与 torch.stft center=True 一致）。
 * 参数：st 已初始化；n_samples 实际采样点数。
 * 返回：帧数；st 为 NULL 返回 0。 */
int audio_stft_num_frames(const AudioStft *st, int n_samples);

/* 短时傅里叶分析：时域 -> 复数谱。
 * 参数：st 已初始化；common 共享上下文（提供 n_fft/hop/n_freq/max_frames 与输出缓存）；
 *       scratch 临时工作区；in 输入时域 [n_samples]；n_samples 不超过 max_samples。
 * 输出：common->spec_re/spec_im（布局 [T][n_freq]），并更新 common->cur_frames。
 * 返回：0 成功；参数非法、维度不匹配或长度越界返回 -1。 */
int audio_stft_process(AudioStft *st, AudioCommon *common, float *scratch,
                       const float *in, int n_samples);

/* 复数短时傅里叶合成。
 * 参数：st 已初始化；common 提供降噪后的复数谱（out_re/out_im，布局 [T][n_freq]）；
 *       scratch 临时工作区；n_samples 输出采样点数；out 输出缓存 [n_samples]。
 * 返回：0 成功；参数非法、维度不匹配或长度越界返回 -1。 */
int audio_stft_synthesize(AudioStft *st, AudioCommon *common, float *scratch,
                          int n_samples, float *out);

#endif
