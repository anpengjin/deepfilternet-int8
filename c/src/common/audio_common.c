#include "audio_common.h"

#include <string.h>

#include "audio_error.h"

/* get_size 入参保护：输出指针非空，尺寸参数为正。 */
static int audio_common_get_size_args_check(int n_freq, int block_frames, const size_t *bytes) {
    if (!bytes || n_freq <= 0 || block_frames <= 0) return AUDIO_COMMON_ERROR_PARAM;
    return AUDIO_OK;
}

/* init 入参保护：句柄/内存池非空，参数自洽（n_freq = n_fft/2+1，块帧数 ≥ 上下文半径）。 */
static int audio_common_init_args_check(const AudioCommon *common_module, int n_fft, int hop, int n_freq,
                                        int block_frames, int max_samples,
                                        const AudioArena *arena) {
    if (!common_module || !arena) return AUDIO_COMMON_ERROR_PARAM;
    if (n_fft <= 0 || hop <= 0 || n_freq <= 0 || block_frames <= 0 || max_samples <= 0) {
        return AUDIO_COMMON_ERROR_PARAM;
    }
    if (n_freq != n_fft / 2 + 1) return AUDIO_COMMON_ERROR_PARAM;
    if (block_frames < 2 * AUDIO_STREAM_HALO) return AUDIO_COMMON_ERROR_PARAM;
    return AUDIO_OK;
}

/* 按 init 的分配顺序累加内存需求：spec_re / spec_im / out_re / out_im / vad_frame。 */
static size_t audio_common_size_impl(int n_freq, int block_frames) {
    const size_t enc_plane = (size_t)n_freq * (size_t)(block_frames + 2 * AUDIO_STREAM_HALO);
    const size_t out_plane = (size_t)n_freq * (size_t)block_frames;
    size_t used = 0;
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + enc_plane * sizeof(float); /* spec_re */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + enc_plane * sizeof(float); /* spec_im */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + out_plane * sizeof(float); /* out_re */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + out_plane * sizeof(float); /* out_im */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + (size_t)block_frames;      /* vad_frame */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + (size_t)block_frames * sizeof(float); /* frame_pw */
    return audio_mem_align_up(used, AUDIO_MEM_ALIGN);
}

int audio_common_get_size(int n_freq, int block_frames, size_t *bytes) {
    const int ret = audio_common_get_size_args_check(n_freq, block_frames, bytes);
    if (ret != AUDIO_OK) {
        return ret;
    }
    *bytes = audio_common_size_impl(n_freq, block_frames);
    return AUDIO_OK;
}

int audio_common_init(AudioCommon *common_module, int n_fft, int hop, int n_freq,
                      int block_frames, int max_samples, AudioArena *arena) {
    const int ret = audio_common_init_args_check(common_module, n_fft, hop, n_freq,
                                                 block_frames, max_samples, arena);
    if (ret != AUDIO_OK) {
        return ret;
    }
    memset(common_module, 0, sizeof(*common_module));
    common_module->n_fft = n_fft;
    common_module->hop = hop;
    common_module->n_freq = n_freq;
    common_module->block_frames = block_frames;
    common_module->enc_width = block_frames + 2 * AUDIO_STREAM_HALO;
    common_module->dec_width = block_frames + AUDIO_STREAM_HALO;
    common_module->max_samples = max_samples;

    const size_t enc_plane = (size_t)n_freq * (size_t)common_module->enc_width;
    const size_t out_plane = (size_t)n_freq * (size_t)block_frames;
    common_module->spec_re = (float *)audio_arena_alloc(arena, enc_plane * sizeof(float));
    common_module->spec_im = (float *)audio_arena_alloc(arena, enc_plane * sizeof(float));
    common_module->out_re = (float *)audio_arena_alloc(arena, out_plane * sizeof(float));
    common_module->out_im = (float *)audio_arena_alloc(arena, out_plane * sizeof(float));
    common_module->vad_frame = (unsigned char *)audio_arena_alloc(arena, (size_t)block_frames);
    common_module->frame_pw = (float *)audio_arena_alloc(arena, (size_t)block_frames * sizeof(float));
    if (!common_module->spec_re || !common_module->spec_im) return AUDIO_COMMON_ERROR_MEM;
    if (!common_module->out_re || !common_module->out_im) return AUDIO_COMMON_ERROR_MEM;
    if (!common_module->vad_frame || !common_module->frame_pw) return AUDIO_COMMON_ERROR_MEM;

    audio_common_reset(common_module);
    return AUDIO_OK;
}

void audio_common_reset(AudioCommon *common_module) {
    if (!common_module) return;
    common_module->spec_head = 0;
    common_module->spec_count = 0;
    common_module->frames_produced = 0;
    common_module->ready_frames = 0;
    common_module->synth_frame = 0;
    common_module->input_done = 0;
    common_module->out_count = 0;
    common_module->vad = 0;
    common_module->agc_from = 0;
    common_module->agc_to = 0;
    common_module->agc_vad = 0;
    if (common_module->vad_frame) {
        memset(common_module->vad_frame, 0, (size_t)common_module->block_frames);
    }
}

void audio_common_deinit(AudioCommon *common_module) {
    if (!common_module) return;
    memset(common_module, 0, sizeof(*common_module));
}
