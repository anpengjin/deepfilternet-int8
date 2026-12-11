#include "audio_api.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "audio_agc.h"
#include "audio_ainr_model.h"
#include "audio_common.h"
#include "audio_error.h"
#include "audio_fft_stft.h"
#include "audio_mem.h"

/* 统一 API 的内部实现，全部成员分配于调用方提供的内存池中。
 * 字段布局只在本文件可见，避免上层依赖模块细节。 */
struct AudioApi {
    AudioCommon common_module;  /* 共享上下文：会话参数 + 输入/输出谱环 + VAD */
    AudioAinrModel ainr_module; /* int8 降噪模型（常驻参数、权重与 GRU 状态） */
    AudioStft stft_module;      /* 流式 STFT/iSTFT 前端（窗 + 环形缓冲 + OLA） */
    AudioAgc agc_module;        /* 自动增益控制（按 VAD 门控） */

    float *scratch;       /* 各模块 apply 共用的临时工作区 */
    size_t scratch_bytes; /* scratch 字节数，便于调试 */
    size_t pool_bytes;    /* 初始化时使用的池大小，便于调试 */
    int block_frames;     /* 每块帧数 */
    int ainr_flag;        /* 1：启用降噪 */
    int agc_flag;         /* 1：启用 AGC */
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

/* 把子模块错误码合成为对外错误码：AUDIO_API_ERROR_BASE + 内层错误码。
 * 参数：ret 子模块返回值（AUDIO_OK 或本 API 段错误码原样返回）。
 * 返回：合成后的对外错误码。 */
static int audio_api_wrap(int ret) {
    if (ret == AUDIO_OK) return AUDIO_OK;
    if (ret <= AUDIO_API_ERROR_BASE) return ret;
    return AUDIO_API_ERROR_BASE + ret;
}

/* ---------------- 参数保护性校验 ---------------- */

/* 配置项校验：模型路径非空，采样点数上限为正，块帧数合法。 */
static int audio_api_config_check(const AudioApiConfig *cfg) {
    if (!cfg || !cfg->model_path || cfg->model_path[0] == '\0') return AUDIO_API_ERROR_PARAM;
    if (cfg->max_samples <= 0) return AUDIO_API_ERROR_PARAM;
    if (cfg->block_frames != 0 && cfg->block_frames < 2 * AUDIO_STREAM_HALO) {
        return AUDIO_API_ERROR_PARAM;
    }
    return AUDIO_OK;
}

/* get_size 入参保护：校验配置与输出指针。 */
static int audio_api_get_size_args_check(const AudioApiConfig *cfg, const size_t *bytes) {
    if (!bytes) return AUDIO_API_ERROR_PARAM;
    return audio_api_config_check(cfg);
}

/* init 入参保护：校验句柄指针、内存池（非空且 16 字节对齐）、配置。 */
static int audio_api_init_args_check(AudioApi **out_api, const void *pool,
                                     size_t pool_size, const AudioApiConfig *cfg) {
    if (!out_api || !pool || pool_size == 0) return AUDIO_API_ERROR_PARAM;
    if (((uintptr_t)pool & (AUDIO_MEM_ALIGN - 1u)) != 0) {
        fprintf(stderr, "memory pool must be %u-byte aligned\n", AUDIO_MEM_ALIGN);
        return AUDIO_API_ERROR_PARAM;
    }
    return audio_api_config_check(cfg);
}

/* apply 入参保护：校验已初始化句柄、输入输出指针与单次样本数（1..hop）。 */
static int audio_api_apply_args_check(const AudioApi *api_module, const float *input,
                                      int n_samples, const float *out) {
    if (!api_module || !input || !out || !api_module->scratch) return AUDIO_API_ERROR_PARAM;
    if (n_samples <= 0) return AUDIO_API_ERROR_PARAM;
    if (n_samples > api_module->stft_module.hop) return AUDIO_API_ERROR_PARAM;
    return AUDIO_OK;
}

/* ---------------- 统一内存规划 ---------------- */

static int audio_api_plan_build(const AudioApiConfig *cfg, AudioApiPlan *plan) {
    if (!plan) return AUDIO_API_ERROR_PARAM;
    memset(plan, 0, sizeof(*plan));

    const int bf = cfg->block_frames > 0 ? cfg->block_frames : AUDIO_STREAM_BLOCK_DEFAULT;
    if (bf < 2 * AUDIO_STREAM_HALO) return AUDIO_API_ERROR_PARAM;
    plan->block_frames = bf;

    AudioAinrMeta *meta = &plan->ainr_meta;
    int ret = audio_ainr_get_size(cfg->model_path, meta, &plan->model_bytes);
    if (ret != AUDIO_OK) {
        return ret;
    }
    ret = audio_stft_get_size(meta->n_fft, meta->hop, &plan->stft_bytes);
    if (ret != AUDIO_OK) {
        return ret;
    }
    ret = audio_common_get_size(meta->n_freq, bf, &plan->common_bytes);
    if (ret != AUDIO_OK) {
        return ret;
    }

    size_t stft_scratch = 0;
    size_t ainr_scratch = 0;
    ret = audio_stft_get_scratch_size(meta->n_fft, &stft_scratch);
    if (ret != AUDIO_OK) {
        return ret;
    }
    ret = audio_ainr_get_scratch_size(meta, bf, &ainr_scratch);
    if (ret != AUDIO_OK) {
        return ret;
    }
    plan->scratch_bytes = stft_scratch > ainr_scratch ? stft_scratch : ainr_scratch;

    size_t used = handle_bytes();
    used = add_alloc(used, plan->model_bytes);
    used = add_alloc(used, plan->stft_bytes);
    used = add_alloc(used, plan->common_bytes);
    used = add_alloc(used, plan->scratch_bytes);
    plan->total_bytes = used;
    return AUDIO_OK;
}

/* ---------------- 对外 API ---------------- */

int audio_api_get_size(const AudioApiConfig *cfg, size_t *bytes) {
    int ret = audio_api_get_size_args_check(cfg, bytes);
    if (ret != AUDIO_OK) {
        return ret;
    }
    AudioApiPlan plan;
    ret = audio_api_plan_build(cfg, &plan);
    if (ret != AUDIO_OK) {
        return audio_api_wrap(ret);
    }
    *bytes = plan.total_bytes;
    return AUDIO_OK;
}

/* 初始化模型、STFT、common、scratch 与 AGC。
 * 参数：api_module 句柄；plan 内存规划；cfg 配置；arena 内存池。
 * 返回：AUDIO_OK 成功；否则原样返回失败模块的错误码。 */
static int api_init_modules(struct AudioApi *api_module, const AudioApiPlan *plan,
                            const AudioApiConfig *cfg, AudioArena *arena) {
    int ret = audio_ainr_init(&api_module->ainr_module, cfg->model_path, arena);
    if (ret != AUDIO_OK) {
        return ret;
    }
    ret = audio_stft_init(&api_module->stft_module, plan->ainr_meta.n_fft,
                          plan->ainr_meta.hop, arena);
    if (ret != AUDIO_OK) {
        return ret;
    }
    ret = audio_common_init(&api_module->common_module, plan->ainr_meta.n_fft,
                            plan->ainr_meta.hop, plan->ainr_meta.n_freq,
                            plan->block_frames, cfg->max_samples, arena);
    if (ret != AUDIO_OK) {
        return ret;
    }
    if (plan->scratch_bytes > 0) {
        api_module->scratch = (float *)audio_arena_alloc(arena, plan->scratch_bytes);
        if (!api_module->scratch) return AUDIO_API_ERROR_MEM;
    }
    api_module->scratch_bytes = plan->scratch_bytes;
    api_module->block_frames = plan->block_frames;
    api_module->ainr_flag = cfg->ainr_flag != 0;
    api_module->agc_flag = cfg->agc_flag != 0;
    return audio_agc_init(&api_module->agc_module, plan->ainr_meta.hop,
                          AUDIO_AGC_TARGET_DB_DEFAULT);
}

/* 维度一致性与内存规划自检。
 * 参数：api_module 句柄；plan 内存规划；arena 内存池。
 * 返回：AUDIO_OK 一致；AUDIO_API_ERROR_PARAM 维度不匹配；AUDIO_API_ERROR_MEM 规划不一致。 */
static int api_check_init(const struct AudioApi *api_module, const AudioApiPlan *plan,
                          const AudioArena *arena) {
    if (api_module->stft_module.n_freq != api_module->ainr_module.n_freq) {
        fprintf(stderr, "stft/model param mismatch\n");
        return AUDIO_API_ERROR_PARAM;
    }
    if (api_module->common_module.n_freq != api_module->ainr_module.n_freq) {
        fprintf(stderr, "common/model param mismatch\n");
        return AUDIO_API_ERROR_PARAM;
    }
    if (api_module->common_module.hop != api_module->ainr_module.hop) {
        fprintf(stderr, "common/model hop mismatch\n");
        return AUDIO_API_ERROR_PARAM;
    }
    if (audio_arena_used(arena) != plan->total_bytes) {
        fprintf(stderr, "memory plan mismatch: used %zu, expected %zu\n",
                audio_arena_used(arena), plan->total_bytes);
        return AUDIO_API_ERROR_MEM;
    }
    return AUDIO_OK;
}

int audio_api_init(AudioApi **out_api, void *pool, size_t pool_size,
                   const AudioApiConfig *cfg) {
    int ret = audio_api_init_args_check(out_api, pool, pool_size, cfg);
    if (ret != AUDIO_OK) {
        return ret;
    }

    AudioApiPlan plan;
    ret = audio_api_plan_build(cfg, &plan);
    if (ret != AUDIO_OK) {
        return audio_api_wrap(ret);
    }
    if (pool_size < plan.total_bytes) {
        fprintf(stderr, "pool too small: need %zu, got %zu\n", plan.total_bytes, pool_size);
        return AUDIO_API_ERROR_MEM;
    }

    AudioArena arena;
    audio_arena_init(&arena, pool, pool_size);
    struct AudioApi *api_module =
        (struct AudioApi *)audio_arena_alloc(&arena, handle_bytes());
    if (!api_module) return AUDIO_API_ERROR_MEM;
    memset(api_module, 0, sizeof(*api_module));
    api_module->pool_bytes = pool_size;

    ret = api_init_modules(api_module, &plan, cfg, &arena);
    if (ret != AUDIO_OK) {
        return audio_api_wrap(ret);
    }
    ret = api_check_init(api_module, &plan, &arena);
    if (ret != AUDIO_OK) {
        return audio_api_wrap(ret);
    }
    *out_api = api_module;
    return AUDIO_OK;
}

int audio_api_hop(const AudioApi *api_module) {
    if (!api_module) return AUDIO_API_ERROR_PARAM;
    return api_module->stft_module.hop;
}

int audio_api_apply(AudioApi *api_module, const float *input, int n_samples, float *out) {
    int ret = audio_api_apply_args_check(api_module, input, n_samples, out);
    if (ret != AUDIO_OK) {
        return ret;
    }

    AudioCommon *common_module = &api_module->common_module;
    AudioAinrModel *ainr_module = &api_module->ainr_module;
    AudioStft *stft_module = &api_module->stft_module;
    AudioAgc *agc_module = &api_module->agc_module;
    float *scratch = api_module->scratch;

    /* 一拍（10 ms）：FFT 缓存拼帧 -> 分块降噪 -> 合成一帧 -> AGC */
    ret = audio_fft_apply(stft_module, common_module, scratch, input, n_samples);
    if (ret != AUDIO_OK) {
        return audio_api_wrap(ret);
    }
    if (api_module->ainr_flag) {
        ret = audio_ainr_apply(ainr_module, common_module, scratch);
    } else {
        ret = audio_ainr_bypass(ainr_module, common_module);
    }
    if (ret != AUDIO_OK) {
        return audio_api_wrap(ret);
    }

    const int produced = audio_ifft_apply(stft_module, common_module, scratch, out,
                                          stft_module->hop);
    if (produced < 0) {
        return audio_api_wrap(produced);
    }
    if (api_module->agc_flag) {
        ret = audio_agc_apply(agc_module, common_module, out, scratch);
        if (ret != AUDIO_OK) {
            return audio_api_wrap(ret);
        }
    }
    return produced;
}

/* 排空判断：输入已冲刷、所有帧已合成、且尾部样本已输出。 */
static int audio_api_drained(const AudioApi *api_module) {
    const AudioCommon *common_module = &api_module->common_module;
    const AudioStft *stft_module = &api_module->stft_module;
    if (!common_module->input_done) return 0;
    if (common_module->synth_frame < common_module->frames_produced) return 0;
    return stft_module->emitted >= (long long)stft_module->pad + stft_module->in_count;
}

int audio_api_flush(AudioApi *api_module, float *out, int out_cap) {
    if (!api_module || !out || out_cap <= 0) return AUDIO_API_ERROR_PARAM;

    AudioCommon *common_module = &api_module->common_module;
    AudioAinrModel *ainr_module = &api_module->ainr_module;
    AudioStft *stft_module = &api_module->stft_module;
    AudioAgc *agc_module = &api_module->agc_module;
    float *scratch = api_module->scratch;

    /* 首次调用送入尾部反射，此后逐拍排空残余帧与尾部样本 */
    int ret = audio_fft_flush(stft_module, common_module, scratch);
    if (ret != AUDIO_OK) {
        return audio_api_wrap(ret);
    }
    while (!audio_api_drained(api_module)) {
        if (api_module->ainr_flag) {
            ret = audio_ainr_apply(ainr_module, common_module, scratch);
        } else {
            ret = audio_ainr_bypass(ainr_module, common_module);
        }
        if (ret != AUDIO_OK) {
            return audio_api_wrap(ret);
        }

        const int produced = audio_ifft_apply(stft_module, common_module, scratch, out,
                                              out_cap);
        if (produced < 0) {
            return audio_api_wrap(produced);
        }
        if (api_module->agc_flag) {
            ret = audio_agc_apply(agc_module, common_module, out, scratch);
            if (ret != AUDIO_OK) {
                return audio_api_wrap(ret);
            }
        }
        if (produced > 0) return produced;
    }
    return AUDIO_OK;
}

void audio_api_deinit(AudioApi *api_module) {
    if (!api_module) return;
    audio_ainr_deinit(&api_module->ainr_module);
    audio_stft_deinit(&api_module->stft_module);
    audio_common_deinit(&api_module->common_module);
    audio_agc_deinit(&api_module->agc_module);
    memset(api_module, 0, sizeof(*api_module));
}
