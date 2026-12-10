#ifndef AUDIO_COMMON_H
#define AUDIO_COMMON_H

/* 统一前缀：audio_ + 模块前缀(common_)
 * 通道共享上下文（common channel context）。
 *
 * 设计约定：
 *   - common 保存一次音频会话中所有模块共用的只读参数，以及跨模块传递的复数谱缓存
 *     （spec_re/spec_im：STFT 分析输出；out_re/out_im：降噪模型输出，供合成使用）；
 *   - 模块私有的临时工作区不放在 common，而是由调用方按 get_scratch_size 传入 scratch；
 *   - 各模块 process 的统一签名：模块通道结构体 + common + scratch + 具体输入输出，
 *     n_fft/hop/帧数等细节由模块内部从 common 读取；
 *   - common 本身也由内存池分配（见 audio_common_init）。 */

#include "audio_mem.h"

typedef struct {
    int n_fft;       /* STFT 点数 */
    int hop;         /* 帧移 */
    int n_freq;      /* 频点数 = n_fft/2 + 1 */
    int max_samples; /* 单次处理允许的最大采样点数 */
    int max_frames;  /* 最大帧数 = 1 + max_samples/hop */
    int cur_frames;  /* 本次处理的帧数，由 STFT 分析阶段写入 */
    float *spec_re;  /* 分析实部 [max_frames][n_freq] */
    float *spec_im;  /* 分析虚部 [max_frames][n_freq] */
    float *out_re;   /* 降噪输出实部 [max_frames][n_freq] */
    float *out_im;   /* 降噪输出虚部 [max_frames][n_freq] */
} AudioCommon;

/* 计算 common 所需内存池字节数（4 个 [n_freq][max_frames] float 缓存，含对齐填充）。
 * 参数：n_freq 频点数；max_frames 最大帧数。
 * 返回：0 成功写入 *bytes；参数非法返回 -1。 */
int audio_common_get_size(int n_freq, int max_frames, size_t *bytes);

/* 在内存池上初始化共享上下文并分配复数谱缓存。
 * 参数：c 调用方提供的结构体；n_fft/hop/n_freq/max_samples/max_frames 会话参数；
 *       arena 已初始化的内存池。
 * 返回：0 成功；参数非法或内存不足返回 -1。 */
int audio_common_init(AudioCommon *c, int n_fft, int hop, int n_freq,
                      int max_samples, int max_frames, AudioArena *arena);

/* 清空共享上下文（不释放内存池）。参数 c 可为 NULL。 */
void audio_common_deinit(AudioCommon *c);

#endif
