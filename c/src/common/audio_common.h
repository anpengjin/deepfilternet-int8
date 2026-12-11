#ifndef AUDIO_COMMON_H
#define AUDIO_COMMON_H

/* 统一前缀：audio_ + 模块前缀(common_)
 * 通道共享上下文（common channel context）：流式会话的公共参数与跨模块谱缓存。
 *
 * 流式内存模型（与音频时长无关）：
 *   - 输入谱环 spec_re/spec_im 只保留最近 enc_width 帧，供模型分块取用；
 *   - 输出谱环 out_re/out_im 只保留一个块的 block_frames 帧，供合成逐帧消费；
 *   - 所有缓存容量只由 block_frames 决定，与输入采样点数无关。
 *
 * 帧号约定：所有帧号都是「绝对帧号」（从 0 开始，整段音频连续编号）。
 * 一个模型块从帧 s 开始，产出帧 [s, s+block_frames)；
 * 它需要输入帧 [s-halo, s+block_frames+halo-1]：
 *   编码器 3 层卷积各需 ±1 帧 → 上下文半径 3；
 *   解码器再需 ±3 帧 → 共 ±6 帧。 */

#include "audio_mem.h"

#define AUDIO_STREAM_HALO 6           /* 编解码器合计的时域上下文半径（帧） */
#define AUDIO_STREAM_HIST 6           /* GRU 跨块保留的 g 帧数 */
#define AUDIO_STREAM_BLOCK_DEFAULT 32 /* 默认每块产出的帧数 */

typedef struct {
    int n_fft;         /* STFT 点数 */
    int hop;           /* 帧移（本工程 160 = 10 ms @16 kHz） */
    int n_freq;        /* 频点数 = n_fft/2 + 1 */
    int block_frames;  /* N：一个模型块产出的帧数 */
    int enc_width;     /* 编码器缓存帧数 = N + 2*halo */
    int dec_width;     /* 解码器缓存帧数 = N + halo */
    int max_samples;   /* 配置合法性字段（仅校验），不参与容量计算 */

    long long spec_head;      /* 谱环中最早帧的绝对帧号 */
    int spec_count;           /* 谱环中有效帧数 */
    long long frames_produced;/* STFT 已产出的帧总数（= 总帧数 T） */
    long long ready_frames;   /* 已产出降噪谱的帧数，[0, ready_frames) 可合成 */
    long long synth_frame;    /* 下一个待合成帧号 */
    int input_done;           /* 1：所有（含反射）样本已送入 STFT */
    int out_count;            /* 输出谱环中待合成帧数 */
    int vad;                  /* 最近一帧的 VAD 判决：1 有声 / 0 静音 */

    int agc_from;             /* 本次新写出样本区间 [from, to)，供 AGC 消费 */
    int agc_to;
    int agc_vad;              /* 该区间对应的 VAD 判决 */

    float *spec_re; /* 输入谱实部 [enc_width][n_freq] */
    float *spec_im; /* 输入谱虚部 [enc_width][n_freq] */
    float *out_re;  /* 输出谱实部 [block_frames][n_freq] */
    float *out_im;  /* 输出谱虚部 [block_frames][n_freq] */
    unsigned char *vad_frame; /* 当前块每帧的 VAD 判决 [block_frames] */
    float *frame_pw;          /* 当前块每帧输入能量 [block_frames]（VAD 复核用） */
} AudioCommon;

/* 计算 common 所需内存池字节数（谱环 + 输出环，含对齐填充）。
 * 参数：n_freq 频点数；block_frames 每块帧数；bytes 输出字节数。
 * 返回：AUDIO_OK 成功；参数非法返回 AUDIO_COMMON_ERROR_PARAM。 */
int audio_common_get_size(int n_freq, int block_frames, size_t *bytes);

/* 在内存池上初始化共享上下文并分配谱环。
 * 参数：common_module 调用方提供的结构体；n_fft/hop/n_freq/block_frames 会话参数；
 *       max_samples 单次处理上限（仅校验）；arena 已初始化的内存池。
 * 返回：AUDIO_OK 成功；参数非法返回 AUDIO_COMMON_ERROR_PARAM，内存不足返回 AUDIO_COMMON_ERROR_MEM。 */
int audio_common_init(AudioCommon *common_module, int n_fft, int hop, int n_freq,
                      int block_frames, int max_samples, AudioArena *arena);

/* 复位流式会话状态（帧号、计数），保留已分配内存。 */
void audio_common_reset(AudioCommon *common_module);

/* 清空共享上下文（不释放内存池）。参数 c 可为 NULL。 */
void audio_common_deinit(AudioCommon *common_module);

#endif
