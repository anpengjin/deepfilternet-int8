#include "audio_agc.h"

#include <math.h>
#include <string.h>

#include "audio_error.h"
#include "audio_mem.h"

/* AGC 每拍（10 ms）按下面的顺序处理，任何一步失败都会让输出电平失真，
 * 所以顺序不能调换：
 *   1) 求本拍峰值 peak，平滑成 level_db（上升快、回落慢）；
 *   2) 由 target_db - level_db 得到期望增益，按 VAD 决定收敛方向与速度；
 *   3) 用 peak 收紧增益上限，保证本拍输出峰值不超过目标（当拍立即生效）；
 *   4) 把 dB 换成线性增益，在帧内逐样本线性插值并施加、限幅；
 *   5) 更新 prev_gain，供下一拍插值使用。
 * 单位约定：peak 为线性幅度（0..1 为满幅内），其余以 _db 结尾的字段都是 dBFS。 */

/* 默认参数：目标 -3 dBFS（峰值口径），增益范围与平滑速度按 10 ms/帧整定。
 * 系数是根据"10 ms 一拍"标定的等效时间常数，改 hop 时需要重新换算。 */
#define AUDIO_AGC_TARGET_DB (-3.0f)      /* 目标峰值电平：留 3 dB 余量防溢出 */
#define AUDIO_AGC_MIN_GAIN_DB (-24.0f)   /* 最大衰减 24 dB：再响也不过度压缩 */
#define AUDIO_AGC_MAX_GAIN_DB (30.0f)    /* 最大提升 30 dB：再弱也不无限放大 */
#define AUDIO_AGC_ATTACK 0.50f           /* 增益下调系数：约 14 ms 收敛，防突发削顶 */
#define AUDIO_AGC_RELEASE 0.12f          /* 增益上调系数：约 79 ms 收敛，避免呼吸感 */
#define AUDIO_AGC_LEVEL_RISE 0.60f       /* 电平上升系数：约 11 ms，语音起音快速跟上 */
#define AUDIO_AGC_LEVEL_FALL 0.10f       /* 电平回落系数：约 95 ms，单帧静音不拉低电平 */
#define AUDIO_AGC_PEAK_EPS 1e-7f         /* 低于该峰值视为数字静音（约 -140 dBFS） */
#define AUDIO_AGC_SILENCE_REL 0.08f      /* 静音时增益回落到 0 dB 的系数：约 120 ms */
#define AUDIO_AGC_SILENCE_DB (-120.0f)   /* level_db 的初值：表示"尚未观测到信号" */
#define AUDIO_AGC_OBSERVED_DB (-119.0f)  /* 高于此值认为已有电平观测，可参与平滑 */

/* 入参保护：字节数输出指针非空。 */
static int audio_agc_size_args_check(const size_t *bytes) {
    return bytes ? AUDIO_OK : AUDIO_AGC_ERROR_PARAM;
}

/* 求一块样本的峰值（绝对值最大），作为本拍的电平原始观测。
 * 参数：samples 样本数组；count 样本数（> 0）。
 * 返回：峰值（线性幅度，>= 0）。
 * 说明：峰值口径与削顶边界一致；全零时返回 0，由调用方按静音处理。 */
static float audio_agc_frame_peak(const float *samples, int count) {
    float peak = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float value = fabsf(samples[i]);
        if (value > peak) peak = value;
    }
    return peak;
}

/* 帧峰值 -> 平滑电平（一阶 IIR：上升快、回落慢）。
 * 参数：agc_module 已初始化（读写 level_db）；peak 当前帧峰值（线性幅度）。
 * 返回：无。
 * 公式：L <- L + a*(P - L)，其中 P=20log10(peak)，
 *       a = LEVEL_RISE（P > L，语音起音）或 LEVEL_FALL（P <= L，回落）。
 * 说明：首次观测（level_db 仍为哨兵 -120）直接赋值，避免从 -120 dB 慢慢爬升；
 *       峰值为数字静音时直接返回，保持上一拍电平不变。 */
static void audio_agc_update_level(AudioAgc *agc_module, float peak) {
    if (peak <= AUDIO_AGC_PEAK_EPS) return;
    const float level_db = 20.0f * log10f(peak);
    if (agc_module->level_db < AUDIO_AGC_OBSERVED_DB) {
        agc_module->level_db = level_db;
        return;
    }
    const float coef =
        level_db > agc_module->level_db ? AUDIO_AGC_LEVEL_RISE : AUDIO_AGC_LEVEL_FALL;
    agc_module->level_db += coef * (level_db - agc_module->level_db);
}

/* 更新本拍增益（dB）：有语音向目标收敛，静音缓慢回落到 0 dB。
 * 参数：agc_module 已初始化（读取 vad / level_db / target_db / attack / release，
 *       读写 gain_db）。
 * 返回：无。
 * 公式（VAD=1 且已有电平观测）：
 *       g* = clamp(target - level, min_gain, max_gain)；
 *       g <- g + b*(g* - g)，b = ATTACK（g* < g，需衰减）或 RELEASE（g* >= g，需提升）。
 * 公式（VAD=0 或尚无电平观测）：g <- g + SILENCE_REL*(0 - g)，
 *       即增益缓慢回到 0 dB——只给语音加提升，不把底噪抬起来（防 noise pumping）。 */
static void audio_agc_update_gain(AudioAgc *agc_module) {
    if (agc_module->vad && agc_module->level_db > AUDIO_AGC_OBSERVED_DB) {
        /* 期望增益 = 目标电平 - 当前电平，并限制在允许范围内 */
        float desired_db = agc_module->target_db - agc_module->level_db;
        if (desired_db < agc_module->min_gain_db) desired_db = agc_module->min_gain_db;
        if (desired_db > agc_module->max_gain_db) desired_db = agc_module->max_gain_db;
        /* 压下来要快（ATTACK），提上去要慢（RELEASE） */
        const float coef =
            desired_db < agc_module->gain_db ? agc_module->attack : agc_module->release;
        agc_module->gain_db += coef * (desired_db - agc_module->gain_db);
        return;
    }
    /* 静音：增益以 SILENCE_REL 的步长回到 0 dB（不追随电平，也不冻结在高增益） */
    agc_module->gain_db += AUDIO_AGC_SILENCE_REL * (0.0f - agc_module->gain_db);
}

/* 瞬时峰值保护：本帧峰值乘增益后不得超过目标电平，保证不削顶。
 * 参数：agc_module 已初始化（读写 gain_db）；peak 当前帧峰值（线性幅度）。
 * 返回：无。
 * 公式：ceiling = clamp(target - 20log10(peak), min_gain, max_gain)；
 *       g <- min(g, ceiling)。
 * 说明：平滑后的增益可能来不及反应（例如上一帧很轻、这一帧突然很响），
 *       这一步是当拍立即生效的"保命"上限，不做平滑。 */
static void audio_agc_limit_gain(AudioAgc *agc_module, float peak) {
    if (peak <= AUDIO_AGC_PEAK_EPS) return;
    /* 让峰值刚好落到目标电平所需的增益上限 */
    float ceiling_db = agc_module->target_db - 20.0f * log10f(peak);
    if (ceiling_db < agc_module->min_gain_db) ceiling_db = agc_module->min_gain_db;
    if (ceiling_db > agc_module->max_gain_db) ceiling_db = agc_module->max_gain_db;
    if (ceiling_db < agc_module->gain_db) agc_module->gain_db = ceiling_db;
}

/* 帧内施加增益：衰减立即生效（不削顶），提升按样本缓慢爬升。
 * 参数：agc_module 已初始化（读取 gain_db / prev_gain，写 prev_gain）；
 *       samples 待处理样本（原地改写）；count 样本数（> 0）。
 * 返回：无。
 * 公式：G = 10^(g/20)；G_start = min(prev_gain, G)；
 *       G[n] = G_start + (G - G_start)*(n+1)/count；
 *       y[n] = clamp(y[n]*G[n], -1, 1)。
 * 说明：衰减时 G < prev_gain，G_start 直接取 G，整帧从头就是低增益，
 *       不给瞬态留削顶机会；提升时从上一拍增益线性爬升，避免阶跃爆音。
 *       最后的 ±1 硬限幅只作兜底（经过峰值保护后理论上不会触发）。 */
static void audio_agc_apply_gain(AudioAgc *agc_module, float *samples, int count) {
    /* 本拍目标线性增益 */
    const float gain_end = powf(10.0f, agc_module->gain_db * 0.05f);
    /* 帧内起点：衰减立即生效，提升才从上一拍增益爬升 */
    const float gain_start = gain_end < agc_module->prev_gain ? gain_end : agc_module->prev_gain;
    /* 每样本的线性增量（count 个样本正好从 start 走到 end） */
    const float step = (gain_end - gain_start) / (float)count;
    for (int i = 0; i < count; ++i) {
        const float gain = gain_start + step * (float)(i + 1);
        float out_sample = samples[i] * gain;
        if (out_sample > 1.0f) out_sample = 1.0f;
        if (out_sample < -1.0f) out_sample = -1.0f;
        samples[i] = out_sample;
    }
    /* 记录本拍结束增益，作为下一拍插值起点（线性域，1.0 = 不放大） */
    agc_module->prev_gain = gain_end;
}

int audio_agc_get_size(size_t *bytes) {
    /* 状态随 AudioApi 嵌入内存池，这里只报告对齐后的结构体大小 */
    const int ret = audio_agc_size_args_check(bytes);
    if (ret != AUDIO_OK) {
        return ret;
    }
    *bytes = audio_mem_align_up(sizeof(AudioAgc), AUDIO_MEM_ALIGN);
    return AUDIO_OK;
}

int audio_agc_init(AudioAgc *agc_module, int hop, float target_db) {
    /* 结构体为空或拍长非法直接拒绝 */
    if (!agc_module || hop <= 0) return AUDIO_AGC_ERROR_PARAM;
    memset(agc_module, 0, sizeof(*agc_module));
    /* 配置：目标电平、增益范围、平滑系数（按 10 ms/拍整定） */
    agc_module->hop = hop;
    agc_module->target_db = target_db;
    agc_module->min_gain_db = AUDIO_AGC_MIN_GAIN_DB;
    agc_module->max_gain_db = AUDIO_AGC_MAX_GAIN_DB;
    agc_module->attack = AUDIO_AGC_ATTACK;
    agc_module->release = AUDIO_AGC_RELEASE;
    /* 运行时状态单独复位，保证 init 后可以直接 apply */
    audio_agc_reset(agc_module);
    return AUDIO_OK;
}

void audio_agc_reset(AudioAgc *agc_module) {
    if (!agc_module) return;
    agc_module->vad = 0;
    /* 哨兵值：表示"尚未观测到信号"，首个非静音帧会直接置位而不是平滑 */
    agc_module->level_db = AUDIO_AGC_SILENCE_DB;
    /* 增益从 0 dB 开始：不改变原始电平，由后续帧慢慢收敛到目标 */
    agc_module->gain_db = 0.0f;
    agc_module->prev_gain = 1.0f;
}

/* 五步串联处理一块样本（模块内部实现，调用方不直接用）。
 * 参数：agc_module 已初始化；samples 待处理样本；count 样本数。
 * 返回：AUDIO_OK 成功；指针为空或 count <= 0 返回 AUDIO_AGC_ERROR_PARAM。 */
static int audio_agc_process(AudioAgc *agc_module, float *samples, int count) {
    if (!samples || count <= 0) return AUDIO_AGC_ERROR_PARAM;
    /* 1) 本拍峰值：电平与峰值保护都用它，只算一次 */
    const float peak = audio_agc_frame_peak(samples, count);
    /* 2) 平滑电平：上升快、回落慢 */
    audio_agc_update_level(agc_module, peak);
    /* 3) 更新增益：有语音向目标收敛，静音回落到 0 dB */
    audio_agc_update_gain(agc_module);
    /* 4) 按本拍峰值收紧增益上限，保证不削顶（当拍生效） */
    audio_agc_limit_gain(agc_module, peak);
    /* 5) 帧内线性插值施加增益并限幅 */
    audio_agc_apply_gain(agc_module, samples, count);
    return AUDIO_OK;
}

int audio_agc_apply(AudioAgc *agc_module, AudioCommon *common_module, float *out,
                    float *scratch) {
    (void)scratch; /* 统一接口预留：本模块不需要临时区 */
    if (!agc_module || !common_module || !out) return AUDIO_AGC_ERROR_PARAM;
    /* iSTFT 每拍登记"本次新写出的样本区间"与对应 VAD，读完即清空，
     * 避免同一段样本被重复施加增益 */
    const int from = common_module->agc_from;
    const int to = common_module->agc_to;
    common_module->agc_from = 0;
    common_module->agc_to = 0;
    /* 本拍没有新样本（例如预热阶段尚未合成出帧）：不更新状态，直接返回 */
    if (to <= from) return AUDIO_OK;

    /* VAD 按帧给出：1 语音 / 0 静音，决定增益更新方向（见 audio_agc_update_gain） */
    agc_module->vad = common_module->agc_vad;
    return audio_agc_process(agc_module, out + from, to - from);
}

void audio_agc_deinit(AudioAgc *agc_module) {
    if (!agc_module) return;
    /* 状态全部内嵌在调用方内存池里，这里只清空，不释放内存 */
    memset(agc_module, 0, sizeof(*agc_module));
}
