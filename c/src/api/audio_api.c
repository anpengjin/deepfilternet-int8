#include "audio_api.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "audio_ainr_model.h"
#include "audio_common.h"
#include "audio_fft_stft.h"
#include "audio_mem.h"

/* 统一 API 的内部实现，全部成员分配于调用方提供的内存池中。
 * 字段布局只在本文件可见，避免上层依赖模块细节。 */
struct AudioApi {
    AudioCommon common;  /* 共享上下文：会话参数 + 输入/输出谱环 */
    AudioAinrModel ainr; /* int8 降噪模型（常驻参数、权重与 GRU 状态） */
    AudioStft stft;      /* 流式 STFT/iSTFT 前端（窗 + 环形缓冲 + OLA） */
    float *scratch;      /* 各模块 process 共用的临时工作区 */
    size_t scratch_bytes;/* scratch 字节数，便于调试 */
    size_t pool_bytes;   /* 初始化时使用的池大小，便于调试 */
    int block_frames;    /* 每块帧数 */
    long long block_start;/* 下一个待处理块的起始帧 */
    int flushing;        /* 1：输入已结束，允许用零帧补齐块尾 */
};

/* 统一内存规划：只记录各模块 get_size 的结果与分配顺序，不写任何内存。 */
typedef struct {
    AudioAinrMeta ainr_meta; /* 模型维度信息（n_fft/hop/n_freq/dims 等） */
    int block_frames;
    size_t model_bytes;   /* 模型常驻（结构 + 权重 + 状态） */
    size_t stft_bytes;    /* STFT 常驻（窗 + 环形缓冲） */
    size_t common_bytes;  /* 谱环 */
    size_t scratch_bytes; /* 各模块临时工作区的最大值 */
    size_t total_bytes;   /* 完整初始化所需池字节数 */
} AudioApiPlan;

/* 与 arena 对齐规则一致的累加器，供规划精确模拟分配顺序。 */
static size_t add_alloc(size_t used, size_t bytes) {
    return audio_mem_align_up(used, AUDIO_MEM_ALIGN) + bytes;
}

/* 句柄本身也放在池首，并按 16 字节补齐，保证后续模块从对齐地址开始。 */
static size_t handle_bytes(void) {
    return audio_mem_align_up(sizeof(struct AudioApi), AUDIO_MEM_ALIGN);
}

/* ---------------- 参数保护性校验 ---------------- */

/* 配置项校验：模型路径非空，采样点数上限为正，块帧数合法。 */
static int audio_api_config_check(const AudioApiConfig *cfg) {
    if (!cfg || !cfg->model_path || cfg->model_path[0] == '\0') return -1;
    if (cfg->max_samples <= 0) return -1;
    if (cfg->block_frames != 0 && cfg->block_frames < 2 * AUDIO_STREAM_HALO) return -1;
    return 0;
}

/* get_size 入参保护：校验配置与输出指针。 */
static int audio_api_get_size_args_check(const AudioApiConfig *cfg, const size_t *bytes) {
    if (!bytes) return -1;
    return audio_api_config_check(cfg);
}

/* init 入参保护：校验句柄指针、内存池（非空且 16 字节对齐）、配置。 */
static int audio_api_init_args_check(AudioApi **out_api, const void *pool,
                                     size_t pool_size, const AudioApiConfig *cfg) {
    if (!out_api || !pool || pool_size == 0) return -1;
    if (((uintptr_t)pool & (AUDIO_MEM_ALIGN - 1u)) != 0) {
        fprintf(stderr, "memory pool must be %u-byte aligned\n", AUDIO_MEM_ALIGN);
        return -1;
    }
    return audio_api_config_check(cfg);
}

/* process 入参保护：校验已初始化句柄、输入输出指针与采样点范围。 */
static int audio_api_process_args_check(const AudioApi *api, const float *in,
                                        int n_samples, const float *out) {
    if (!api || !in || !out || !api->scratch) return -1;
    const int pad = api->stft.n_fft / 2;
    if (n_samples <= pad || n_samples > api->common.max_samples) return -1;
    return 0;
}

/* ---------------- 统一内存规划 ---------------- */

static int audio_api_plan_build(const AudioApiConfig *cfg, AudioApiPlan *plan) {
    if (!plan) return -1;
    memset(plan, 0, sizeof(*plan));

    const int bf = cfg->block_frames > 0 ? cfg->block_frames : AUDIO_STREAM_BLOCK_DEFAULT;
    if (bf < 2 * AUDIO_STREAM_HALO) return -1;
    plan->block_frames = bf;

    AudioAinrMeta *meta = &plan->ainr_meta;
    if (audio_ainr_get_size(cfg->model_path, meta, &plan->model_bytes) != 0) return -1;
    if (audio_stft_get_size(meta->n_fft, meta->hop, &plan->stft_bytes) != 0) return -1;
    if (audio_common_get_size(meta->n_freq, bf, &plan->common_bytes) != 0) return -1;

    size_t stft_scratch = 0, ainr_scratch = 0;
    if (audio_stft_get_scratch_size(meta->n_fft, &stft_scratch) != 0) return -1;
    if (audio_ainr_get_scratch_size(meta, bf, &ainr_scratch) != 0) return -1;
    plan->scratch_bytes = stft_scratch > ainr_scratch ? stft_scratch : ainr_scratch;

    size_t used = handle_bytes();
    used = add_alloc(used, plan->model_bytes);
    used = add_alloc(used, plan->stft_bytes);
    used = add_alloc(used, plan->common_bytes);
    used = add_alloc(used, plan->scratch_bytes);
    plan->total_bytes = used;
    return 0;
}

/* ---------------- 对外 API ---------------- */

int audio_api_get_size(const AudioApiConfig *cfg, size_t *bytes) {
    if (audio_api_get_size_args_check(cfg, bytes) != 0) return -1;
    AudioApiPlan plan;
    if (audio_api_plan_build(cfg, &plan) != 0) return -1;
    *bytes = plan.total_bytes;
    return 0;
}

int audio_api_init(AudioApi **out_api, void *pool, size_t pool_size, const AudioApiConfig *cfg) {
    if (audio_api_init_args_check(out_api, pool, pool_size, cfg) != 0) return -1;

    AudioApiPlan plan;
    if (audio_api_plan_build(cfg, &plan) != 0) return -1;
    if (pool_size < plan.total_bytes) {
        fprintf(stderr, "pool too small: need %zu, got %zu\n", plan.total_bytes, pool_size);
        return -1;
    }

    AudioArena arena;
    audio_arena_init(&arena, pool, pool_size);

    /* 1) 句柄（池首，按对齐长度分配） */
    struct AudioApi *api = (struct AudioApi *)audio_arena_alloc(&arena, handle_bytes());
    if (!api) return -1;
    memset(api, 0, sizeof(*api));

    /* 2) int8 模型：常驻参数、权重与 GRU 状态 */
    if (audio_ainr_init(&api->ainr, cfg->model_path, &arena) != 0) return -1;

    /* 3) 流式 STFT/iSTFT 前端 */
    if (audio_stft_init(&api->stft, plan.ainr_meta.n_fft, plan.ainr_meta.hop, &arena) != 0) {
        return -1;
    }

    /* 4) 共享上下文：谱环 */
    if (audio_common_init(&api->common, plan.ainr_meta.n_fft, plan.ainr_meta.hop,
                          plan.ainr_meta.n_freq, plan.block_frames,
                          cfg->max_samples, &arena) != 0) {
        return -1;
    }

    /* 5) 各模块共用 scratch */
    if (plan.scratch_bytes > 0) {
        api->scratch = (float *)audio_arena_alloc(&arena, plan.scratch_bytes);
        if (!api->scratch) return -1;
    }
    api->scratch_bytes = plan.scratch_bytes;
    api->pool_bytes = pool_size;
    api->block_frames = plan.block_frames;

    /* 维度一致性检查：STFT / common / 模型必须使用同一套 STFT 参数 */
    if (api->stft.n_freq != api->ainr.n_freq || api->common.n_freq != api->ainr.n_freq ||
        api->common.hop != api->ainr.hop) {
        fprintf(stderr, "stft/model param mismatch\n");
        return -1;
    }

    /* 尺寸自检：规划结果必须与实际切分完全一致，防止公式漂移 */
    if (audio_arena_used(&arena) != plan.total_bytes) {
        fprintf(stderr, "memory plan mismatch: used %zu, expected %zu\n",
                audio_arena_used(&arena), plan.total_bytes);
        return -1;
    }
    *out_api = api;
    return 0;
}

/* 跑一个可处理的块：产出帧 -> 逐帧合成。 */
static int audio_api_pump(AudioApi *api, float *out, int n_out) {
    AudioCommon *c = &api->common;
    for (;;) {
        const long long s = api->block_start;
        if (s >= c->frames_produced) break;
        /* 非冲刷阶段：必须等块尾需要的上下文帧全部产出 */
        if (!api->flushing &&
            c->frames_produced < s + (long long)api->block_frames + AUDIO_STREAM_HALO) {
            break;
        }
        if (audio_ainr_step(&api->ainr, c, api->scratch, s) != 0) return -1;

        long long avail = c->frames_produced - s;
        const int nf = avail < (long long)api->block_frames ? (int)avail : api->block_frames;
        for (int k = 0; k < nf; ++k) {
            if (audio_stft_synthesize_frame(
                    &api->stft, c, api->scratch,
                    c->out_re + (size_t)k * c->n_freq,
                    c->out_im + (size_t)k * c->n_freq,
                    s + k, out, n_out) != 0) {
                return -1;
            }
        }
        api->block_start += api->block_frames;
        c->spec_count -= api->block_frames;
        if (c->spec_count < 0) c->spec_count = 0;
        c->out_count = 0;
    }
    return 0;
}

/* 顺序喂入 n 个样本（每 hop 一次），每次喂完尝试推进模型块。 */
static int audio_api_feed(AudioApi *api, const float *in, int n, float *out, int n_out) {
    int pos = 0;
    while (pos < n) {
        int chunk = n - pos;
        if (chunk > api->stft.hop) chunk = api->stft.hop;
        if (audio_stft_analyze(&api->stft, &api->common, api->scratch, in + pos, chunk) != 0) {
            return -1;
        }
        pos += chunk;
        if (audio_api_pump(api, out, n_out) != 0) return -1;
    }
    return 0;
}

/* 倒序喂入 n 个样本（用于反射填充），每次一个样本。 */
static int audio_api_feed_reversed(AudioApi *api, const float *base, int n,
                                   float *out, int n_out) {
    for (int i = 0; i < n; ++i) {
        const float v = base[-i];
        if (audio_stft_analyze(&api->stft, &api->common, api->scratch, &v, 1) != 0) return -1;
        if (audio_api_pump(api, out, n_out) != 0) return -1;
    }
    return 0;
}

int audio_api_process(AudioApi *api, const float *in, int n_samples, float *out) {
    if (audio_api_process_args_check(api, in, n_samples, out) != 0) return -1;

    AudioCommon *c = &api->common;
    AudioStft *st = &api->stft;
    const int pad = st->pad;

    audio_common_reset(c);
    audio_ainr_reset(&api->ainr);
    audio_stft_reset(st);
    api->block_start = 0;
    api->flushing = 0;

    /* 1) 首部反射：in[pad], in[pad-1], ..., in[1]（等价 torch.stft 的 reflect 填充） */
    if (audio_api_feed_reversed(api, in + pad, pad, out, n_samples) != 0) return -1;
    /* 2) 正式信号 */
    if (audio_api_feed(api, in, n_samples, out, n_samples) != 0) return -1;
    /* 3) 尾部反射：in[n-2], in[n-3], ..., in[n-1-pad] */
    if (audio_api_feed_reversed(api, in + n_samples - 2, pad, out, n_samples) != 0) return -1;
    /* 4) 冲刷：用零帧补齐块尾并处理完所有帧 */
    api->flushing = 1;
    if (audio_api_pump(api, out, n_samples) != 0) return -1;
    /* 5) 输出尾部剩余样本（单边窗归一化，与离线一致） */
    if (audio_stft_flush(st, out, n_samples) != 0) return -1;
    return 0;
}

void audio_api_deinit(AudioApi *api) {
    if (!api) return;
    audio_ainr_deinit(&api->ainr);
    audio_stft_deinit(&api->stft);
    audio_common_deinit(&api->common);
    memset(api, 0, sizeof(*api));
}
