#include "audio_common.h"

#include <string.h>

/* get_size 入参保护：输出指针非空，尺寸参数为正。 */
static int audio_common_get_size_args_check(int n_freq, int block_frames, const size_t *bytes) {
    if (!bytes || n_freq <= 0 || block_frames <= 0) return -1;
    return 0;
}

/* init 入参保护：句柄/内存池非空，参数自洽（n_freq = n_fft/2+1，块帧数 ≥ 上下文半径）。 */
static int audio_common_init_args_check(const AudioCommon *c, int n_fft, int hop, int n_freq,
                                        int block_frames, int max_samples,
                                        const AudioArena *arena) {
    if (!c || !arena) return -1;
    if (n_fft <= 0 || hop <= 0 || n_freq <= 0 || block_frames <= 0 || max_samples <= 0) return -1;
    if (n_freq != n_fft / 2 + 1) return -1;
    if (block_frames < 2 * AUDIO_STREAM_HALO) return -1;
    return 0;
}

/* 按 init 的分配顺序累加内存需求：spec_re / spec_im / out_re / out_im。 */
static size_t audio_common_size_impl(int n_freq, int block_frames) {
    const size_t enc_plane = (size_t)n_freq * (size_t)(block_frames + 2 * AUDIO_STREAM_HALO);
    const size_t out_plane = (size_t)n_freq * (size_t)block_frames;
    size_t used = 0;
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + enc_plane * sizeof(float); /* spec_re */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + enc_plane * sizeof(float); /* spec_im */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + out_plane * sizeof(float); /* out_re */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + out_plane * sizeof(float); /* out_im */
    return audio_mem_align_up(used, AUDIO_MEM_ALIGN);
}

int audio_common_get_size(int n_freq, int block_frames, size_t *bytes) {
    if (audio_common_get_size_args_check(n_freq, block_frames, bytes) != 0) return -1;
    *bytes = audio_common_size_impl(n_freq, block_frames);
    return 0;
}

int audio_common_init(AudioCommon *c, int n_fft, int hop, int n_freq,
                      int block_frames, int max_samples, AudioArena *arena) {
    if (audio_common_init_args_check(c, n_fft, hop, n_freq, block_frames, max_samples, arena) != 0) {
        return -1;
    }
    memset(c, 0, sizeof(*c));
    c->n_fft = n_fft;
    c->hop = hop;
    c->n_freq = n_freq;
    c->block_frames = block_frames;
    c->enc_width = block_frames + 2 * AUDIO_STREAM_HALO;
    c->dec_width = block_frames + AUDIO_STREAM_HALO;
    c->max_samples = max_samples;

    const size_t enc_plane = (size_t)n_freq * (size_t)c->enc_width;
    const size_t out_plane = (size_t)n_freq * (size_t)block_frames;
    c->spec_re = (float *)audio_arena_alloc(arena, enc_plane * sizeof(float));
    c->spec_im = (float *)audio_arena_alloc(arena, enc_plane * sizeof(float));
    c->out_re = (float *)audio_arena_alloc(arena, out_plane * sizeof(float));
    c->out_im = (float *)audio_arena_alloc(arena, out_plane * sizeof(float));
    if (!c->spec_re || !c->spec_im || !c->out_re || !c->out_im) return -1;

    audio_common_reset(c);
    return 0;
}

void audio_common_reset(AudioCommon *c) {
    if (!c) return;
    c->spec_head = 0;
    c->spec_count = 0;
    c->frames_produced = 0;
    c->out_count = 0;
}

void audio_common_deinit(AudioCommon *c) {
    if (!c) return;
    memset(c, 0, sizeof(*c));
}
