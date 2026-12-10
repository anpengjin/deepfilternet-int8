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
    AudioCommon common;  /* 共享上下文：会话参数 + 跨模块谱缓存 */
    AudioAinrModel ainr; /* int8 降噪模型（常驻参数与权重） */
    AudioStft stft;      /* STFT/iSTFT 前端（hann 窗） */
    float *scratch;      /* 各模块 process 共用的临时工作区 */
    size_t scratch_bytes;/* scratch 字节数，便于调试 */
    size_t pool_bytes;   /* 初始化时使用的池大小，便于调试 */
};

/* 统一内存规划：只记录各模块 get_size 的结果与分配顺序，不写任何内存。
 * get_size / init 共用同一份规划，保证尺寸计算与实际切分完全一致。 */
typedef struct {
    AudioAinrMeta ainr_meta; /* 模型维度信息（n_fft/hop/n_freq/max_frames 等） */
    size_t model_bytes;      /* audio_ainr_get_size 结果（常驻） */
    size_t stft_bytes;       /* audio_stft_get_size 结果（常驻） */
    size_t common_bytes;     /* audio_common_get_size 结果（谱缓存） */
    size_t scratch_bytes;    /* 各模块临时工作区的最大值 */
    size_t total_bytes;      /* 完整初始化所需池字节数 */
} AudioApiPlan;

/* 与 arena 对齐规则一致的累加器，供规划精确模拟分配顺序。 */
static size_t add_alloc(size_t used, size_t bytes) {
    return audio_mem_align_up(used, AUDIO_MEM_ALIGN) + bytes;
}

/* 句柄本身也放在池首，并按 16 字节补齐，保证后续模块从对齐地址开始。 */
static size_t handle_bytes(void) {
    return audio_mem_align_up(sizeof(struct AudioApi), AUDIO_MEM_ALIGN);
}

/* ---------------- 参数保护性校验（统一集中在此，便于维护） ---------------- */

/* 配置项校验：模型路径非空，最大采样点数为正。 */
static int audio_api_config_check(const AudioApiConfig *cfg) {
    if (!cfg || !cfg->model_path || cfg->model_path[0] == '\0') return -1;
    if (cfg->max_samples <= 0) return -1;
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
    if (n_samples <= api->stft.n_fft / 2 || n_samples > api->common.max_samples) return -1;
    return 0;
}

/* ---------------- 统一内存规划 ---------------- */

/* 依次调用各模块 get_size / get_scratch_size，并按 init 的分配顺序累加总需求：
 * 句柄 -> AINR 常驻 -> STFT 常驻 -> common 谱缓存 -> scratch（各模块临时区取最大值）。 */
static int audio_api_plan_build(const AudioApiConfig *cfg, AudioApiPlan *plan) {
    if (!plan) return -1;
    memset(plan, 0, sizeof(*plan));

    AudioAinrMeta *meta = &plan->ainr_meta;
    if (audio_ainr_get_size(cfg->model_path, cfg->max_samples, meta, &plan->model_bytes) != 0) {
        return -1;
    }
    if (audio_stft_get_size(meta->n_fft, meta->hop, cfg->max_samples, &plan->stft_bytes) != 0) {
        return -1;
    }
    if (audio_common_get_size(meta->n_freq, meta->max_frames, &plan->common_bytes) != 0) {
        return -1;
    }

    size_t stft_scratch = 0, ainr_scratch = 0;
    if (audio_stft_get_scratch_size(meta->n_fft, meta->hop, cfg->max_samples, &stft_scratch) != 0) {
        return -1;
    }
    if (audio_ainr_get_scratch_size(meta, &ainr_scratch) != 0) return -1;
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

/* 实现见头文件：校验参数后由统一规划给出内存池字节数。 */
int audio_api_get_size(const AudioApiConfig *cfg, size_t *bytes) {
    if (audio_api_get_size_args_check(cfg, bytes) != 0) return -1;

    AudioApiPlan plan;
    if (audio_api_plan_build(cfg, &plan) != 0) return -1;

    *bytes = plan.total_bytes;
    return 0;
}

/* 实现见头文件：在调用方内存池上按统一规划切分，并调用各模块 init。 */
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

    /* 2) int8 模型：常驻参数与权重，来自内存池 */
    if (audio_ainr_init(&api->ainr, cfg->model_path, cfg->max_samples, &arena) != 0) {
        return -1;
    }

    /* 3) STFT/iSTFT 前端：hann 窗 */
    if (audio_stft_init(&api->stft, plan.ainr_meta.n_fft, plan.ainr_meta.hop,
                        cfg->max_samples, &arena) != 0) {
        return -1;
    }

    /* 4) 共享上下文：会话参数与复数谱缓存（spec_re/im、out_re/im） */
    if (audio_common_init(&api->common, plan.ainr_meta.n_fft, plan.ainr_meta.hop,
                          plan.ainr_meta.n_freq, cfg->max_samples,
                          plan.ainr_meta.max_frames, &arena) != 0) {
        return -1;
    }

    /* 5) 各模块共用 scratch */
    if (plan.scratch_bytes > 0) {
        api->scratch = (float *)audio_arena_alloc(&arena, plan.scratch_bytes);
        if (!api->scratch) return -1;
    }
    api->scratch_bytes = plan.scratch_bytes;
    api->pool_bytes = pool_size;

    /* 维度一致性检查：STFT / common / 模型必须使用同一套 STFT 参数 */
    if (api->stft.n_freq != api->ainr.n_freq || api->common.n_freq != api->ainr.n_freq) {
        fprintf(stderr, "stft/model freq mismatch\n");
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

/* 实现见头文件：依次调用各模块 process，自身不做任何算法细节。 */
int audio_api_process(AudioApi *api, const float *in, int n_samples, float *out) {
    if (audio_api_process_args_check(api, in, n_samples, out) != 0) return -1;

    /* 统一调用约定：模块通道结构体 + common 共享上下文 + scratch + 具体输入输出。
     * n_fft/hop/帧数等细节由各模块从 common 或自身状态中读取。 */
    if (audio_stft_process(&api->stft, &api->common, api->scratch, in, n_samples) != 0) {
        return -1;
    }
    if (audio_ainr_process(&api->ainr, &api->common, api->scratch) != 0) {
        return -1;
    }
    if (audio_stft_synthesize(&api->stft, &api->common, api->scratch, n_samples, out) != 0) {
        return -1;
    }
    return 0;
}

/* 实现见头文件：清理模块状态；内存池由调用方回收。 */
void audio_api_deinit(AudioApi *api) {
    if (!api) return;
    audio_ainr_deinit(&api->ainr);
    audio_stft_deinit(&api->stft);
    audio_common_deinit(&api->common);
    memset(api, 0, sizeof(*api));
}
