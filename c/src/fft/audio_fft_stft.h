#ifndef AUDIO_FFT_STFT_H
#define AUDIO_FFT_STFT_H

/* 统一前缀：audio_ + 模块前缀(fft_)
 * 流式 STFT/iSTFT 前端。输入按 10 ms（hop）一段送入，输出也按 hop 逐段产出，
 * 常驻内存与音频时长无关。
 *
 * 与离线 torch.stft(center=True, pad_mode='reflect') 的等价关系：
 *   - 首部反射 in[pad], in[pad-1], ..., in[1] 由 head_buf 缓存前 pad+1 个样本后自动送出；
 *   - 尾部反射 in[n-2], ..., in[n-1-pad] 由 tail_ring 保存最近 pad+1 个样本，在
 *     `audio_fft_flush` 时自动送出；
 *   - 分析窗看到的序列与离线反射填充完全一致，帧号 t 对应离线第 t 帧。
 *
 * 流式时延：第 i 个输出样本需要 padded 位置 i+pad 所在帧，因此输出相对输入落后
 * 约 pad + 一帧；模型分块还会再增加 block+HALO 帧的前视。启动阶段 apply 的返回
 * 产出数可能为 0，稳定后每次调用进 hop 个样本、出 hop 个样本。
 *
 * 内存模型：
 *   - window/inring/ola/env/out_buf 五块常驻缓冲（5*n_fft）与首尾反射缓冲
 *     （2*(pad+1)）在 init 时从内存池分配；
 *   - 逐帧 FFT 使用的 re/im 由调用方 scratch 提供（2*n_fft float）。 */

#include "audio_common.h"
#include "audio_mem.h"

typedef struct {
    int n_fft;     /* FFT 点数，必须为 2 的幂 */
    int hop;       /* 帧移（10 ms = 160 点 @16 kHz） */
    int n_freq;    /* 频点数 = n_fft/2 + 1 */
    int pad;       /* 半窗长 = n_fft/2（反射填充长度） */
    float *window; /* 周期 hann 窗 [n_fft] */
    float *inring; /* 输入环形缓冲 [n_fft] */
    float *ola;    /* 合成叠加缓冲 [n_fft] */
    float *env;    /* 叠加窗能量 [n_fft] */
    float *head_buf;  /* 首部反射所需的前 pad+1 个样本 [pad+1] */
    float *tail_ring; /* 最近 pad+1 个样本，供尾部反射 [pad+1] */
    float *out_buf;   /* 本次合成产出的时域样本 [n_fft] */

    long long fed;       /* 已送入的 padded 样本总数 */
    long long frame_idx; /* 下一帧号 */
    long long emitted;   /* 已输出的 padded 位置数 */
    long long in_count;  /* 已接收的正式样本数（不含反射） */
    int head_fill;       /* head_buf 已缓存样本数 */
    int head_done;       /* 1：首部反射已送出 */
    int tail_pos;        /* tail_ring 写位置 */
    int tail_count;      /* tail_ring 有效样本数（<= pad+1） */
} AudioStft;

/* 计算常驻内存字节数；参数非法返回 AUDIO_FFT_ERROR_PARAM。 */
int audio_stft_get_size(int n_fft, int hop, size_t *bytes);

/* 计算逐帧临时区字节数（re/im 各 n_fft 个 float）。 */
int audio_stft_get_scratch_size(int n_fft, size_t *bytes);

/* 在内存池上初始化：分配环形缓冲并生成 hann 窗。 */
int audio_stft_init(AudioStft *stft_module, int n_fft, int hop, AudioArena *arena);

/* 清空状态（不释放内存池）。 */
void audio_stft_deinit(AudioStft *stft_module);

/* 复位流式会话（清空环形缓冲、反射缓冲与计数）。 */
void audio_stft_reset(AudioStft *stft_module);

/* 喂入 count 个样本，产出所有已凑满的帧到 common 谱环。
 * 参数：stft_module 已初始化；common_module 提供谱环与容量；scratch 临时区；
 *       input 输入样本；count 样本数。
 * 返回：AUDIO_OK 成功；参数/维度非法返回 AUDIO_FFT_ERROR_PARAM，谱环容量不足返回
 *       AUDIO_FFT_ERROR_CAPACITY。 */
int audio_stft_analyze(AudioStft *stft_module, AudioCommon *common_module, float *scratch,
                       const float *input, int count);

/* 合成一帧：out_re/out_im 为该帧降噪后复数谱 [n_freq]，frame 为绝对帧号。
 * 合成后把已完成 OLA 的 hop 个样本写入 stft_module->out_buf（跳过前导反射区）。
 * 返回：本次产出的样本数（>= 0）；参数/维度非法返回 AUDIO_FFT_ERROR_PARAM，out_buf
 *       溢出返回 AUDIO_FFT_ERROR_CAPACITY。 */
int audio_stft_synthesize_frame(AudioStft *stft_module, AudioCommon *common_module,
                                float *scratch,
                                const float *out_re, const float *out_im,
                                long long frame);

/* FFT 模块入口：送入一段正式信号样本（典型一个 hop = 10 ms）。
 * 前 pad+1 个样本先缓存，凑满后自动送出首部反射，之后逐样本分析，凑满一帧就
 * 写一帧输入谱；同时维护尾部反射缓冲。
 * 参数：input 正式信号；n_samples 本次样本数（1..hop）。
 * 返回：AUDIO_OK 成功；参数非法返回 AUDIO_FFT_ERROR_PARAM，已进入冲刷阶段返回
 *       AUDIO_FFT_ERROR_STATE。 */
int audio_fft_apply(AudioStft *stft_module, AudioCommon *common_module, float *scratch,
                    const float *input, int n_samples);

/* FFT 模块冲刷：把 tail_ring 中的尾部反射送出，然后置 common->input_done=1。
 * 参数：stft_module/common_module/scratch 已初始化，且已送入超过 pad 个样本。
 * 返回：AUDIO_OK 成功（重复调用直接返回 AUDIO_OK）；参数非法返回 AUDIO_FFT_ERROR_PARAM，
 *       反射样本不足返回 AUDIO_FFT_ERROR_STATE。 */
int audio_fft_flush(AudioStft *stft_module, AudioCommon *common_module, float *scratch);

/* iFFT 模块入口：若有一帧降噪谱就合成一帧并拷出；全部帧合成完后补齐尾部样本。
 * 参数：out 输出缓冲；out_cap 容量（每次产出不超过 hop，尾部补齐不超过 pad）。
 * 返回：本次产出样本数（可为 0）；参数非法返回 AUDIO_FFT_ERROR_PARAM，out 容量不足返回
 *       AUDIO_FFT_ERROR_CAPACITY。 */
int audio_ifft_apply(AudioStft *stft_module, AudioCommon *common_module, float *scratch,
                     float *out, int out_cap);

#endif
