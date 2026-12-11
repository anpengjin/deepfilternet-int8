#ifndef AUDIO_AGC_H
#define AUDIO_AGC_H

/* 统一前缀：audio_ + 模块前缀(agc_)
 * 自动增益控制（AGC）：按拍估计电平，向目标电平平滑收敛，逐样本插值施加增益。
 *
 * 处理粒度：每拍 10 ms（hop = 160 @ 16 kHz）。每拍拿到的是 iSTFT 本次新写出的
 * 时域样本与一个 VAD 标志，原地改写后交还，长度不变。
 *
 * 电平口径：平滑后的「帧峰值」，目标默认 -3 dBFS。
 *   - 峰值 dBFS = 20*log10(max|y[n]|)，与削顶边界直接对应；
 *   - 有语音（VAD=1）才更新增益：衰减快（attack）、提升慢（release）；
 *   - 静音段（VAD=0）增益缓慢回落到 0 dB，等价于"只给语音加提升"，
 *     避免把底噪一起放大（noise pumping）；
 *   - 增益限幅在 [-24, +30] dB，每帧再按"本帧峰值不超目标"收紧，
 *     输出最后硬限幅到 [-1, 1]。
 *
 * 平滑性保证：
 *   - 每帧只算一个目标增益，帧内按样本线性插值，避免阶跃爆音；
 *   - 衰减当帧立即全量生效（防瞬态削顶），提升才按帧爬升。
 *
 * 内存模型：无动态缓冲，状态全部在结构体内，由调用方（API 层）嵌入，
 * 不占用内存池；deinit 只清状态、不释放内存。 */

#define AUDIO_AGC_TARGET_DB_DEFAULT (-3.0f) /* 默认目标电平：-3 dBFS（峰值口径） */

#include "audio_common.h"

/* AGC 全部运行时状态。所有 dB 量都是 dBFS（0 dB 对应满幅 ±1.0）。
 * 生命周期：init 一次 → 每拍 apply → deinit；reset 用于开始新一段音频。 */
typedef struct {
    int hop;           /* 帧移（样本数），仅用于记录本模块的拍长，当前不参与计算 */
    int vad;           /* 当前拍 VAD：1 语音 / 0 静音（每拍由 audio_agc_apply 从 common 写入） */
    float target_db;   /* 目标电平（dBFS，峰值口径），默认 -3 */
    float min_gain_db; /* 增益下限（dB），默认 -24：再弱也不无限放大 */
    float max_gain_db; /* 增益上限（dB），默认 +30：再响也不无限衰减 */
    float attack;      /* 增益下调系数（0..1，越大越快），=0.5 时约 14 ms 收敛 */
    float release;     /* 增益上调系数（0..1，越大越慢），=0.12 时约 79 ms 收敛 */
    float level_db;    /* 平滑后的帧峰值电平（dBFS），初始哨兵 -120 表示"尚未观测" */
    float gain_db;     /* 当前拍增益（dB），0 表示不变，正数提升、负数衰减 */
    float prev_gain;   /* 上一拍结束时的线性增益（1.0 = 不放大），用于帧内插值起点 */
} AudioAgc;

/* 返回 AGC 常驻状态所需字节数（仅 sizeof 并对齐，便于统一统计内存）。
 * 参数：bytes 输出字节数。
 * 返回：AUDIO_OK 成功；bytes 为空返回 AUDIO_AGC_ERROR_PARAM。 */
int audio_agc_get_size(size_t *bytes);

/* 初始化 AGC 状态：写入目标电平与默认增益范围/平滑系数，并复位运行时状态。
 * 参数：agc_module 调用方提供的结构体内存；hop 帧移（样本，需 > 0）；
 *       target_db 目标电平（dBFS，通常取 AUDIO_AGC_TARGET_DB_DEFAULT）。
 * 返回：AUDIO_OK 成功；指针为空或 hop <= 0 返回 AUDIO_AGC_ERROR_PARAM。 */
int audio_agc_init(AudioAgc *agc_module, int hop, float target_db);

/* 复位运行时状态（保留 init 写入的配置），用于新一段音频从头开始。
 * 参数：agc_module 可为 NULL（直接返回）。
 * 返回：无。 */
void audio_agc_reset(AudioAgc *agc_module);

/* 处理一拍新写出的时域样本：取区间 -> 读 VAD -> 五步处理 -> 原地写回。
 * 参数：agc_module 已初始化；common_module 提供待处理区间 [agc_from, agc_to)
 *       与该区间的 VAD（agc_vad）；out 输出缓冲；scratch 统一接口预留（本模块不用）。
 * 返回：AUDIO_OK 成功（含"本拍无新样本"）；参数非法返回 AUDIO_AGC_ERROR_PARAM。 */
int audio_agc_apply(AudioAgc *agc_module, AudioCommon *common_module, float *out,
                    float *scratch);

/* 清空状态（不释放内存）。
 * 参数：agc_module 可为 NULL（直接返回）。 */
void audio_agc_deinit(AudioAgc *agc_module);

#endif
