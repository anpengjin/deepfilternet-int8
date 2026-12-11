#include "audio_fft_stft.h"

#include <math.h>
#include <string.h>

#include "audio_error.h"
#include "audio_fft_core.h"

#define AUDIO_STFT_PI 3.14159265358979323846

/* 参数合法性：n_fft 为 2 的幂，hop 不超过窗长。 */
static int audio_stft_param_check(int n_fft, int hop) {
    if (n_fft <= 0 || (n_fft & (n_fft - 1)) != 0) return AUDIO_FFT_ERROR_PARAM;
    if (hop <= 0 || hop > n_fft) return AUDIO_FFT_ERROR_PARAM;
    return AUDIO_OK;
}

static int audio_stft_get_size_args_check(int n_fft, int hop, const size_t *bytes) {
    if (!bytes) return AUDIO_FFT_ERROR_PARAM;
    return audio_stft_param_check(n_fft, hop);
}

static int audio_stft_init_args_check(const AudioStft *stft_module, int n_fft, int hop,
                                      const AudioArena *arena) {
    if (!stft_module || !arena) return AUDIO_FFT_ERROR_PARAM;
    return audio_stft_param_check(n_fft, hop);
}

/* 常驻内存：window / inring / ola / env / out_buf 各 n_fft 个 float，
 * 另加首尾反射缓冲各 pad+1 个 float；与 hop、音频时长无关。 */
static size_t audio_stft_size_impl(int n_fft, int hop) {
    const size_t ring = (size_t)(n_fft / 2 + 1);
    size_t used = 0;
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + (size_t)n_fft * sizeof(float); /* window */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + (size_t)n_fft * sizeof(float); /* inring */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + (size_t)n_fft * sizeof(float); /* ola */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + (size_t)n_fft * sizeof(float); /* env */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + (size_t)n_fft * sizeof(float); /* out_buf */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + ring * sizeof(float); /* head_buf */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + ring * sizeof(float); /* tail_ring */
    (void)hop; /* 尺寸不依赖 hop */
    return audio_mem_align_up(used, AUDIO_MEM_ALIGN);
}

int audio_stft_get_size(int n_fft, int hop, size_t *bytes) {
    const int ret = audio_stft_get_size_args_check(n_fft, hop, bytes);
    if (ret != AUDIO_OK) {
        return ret;
    }
    *bytes = audio_stft_size_impl(n_fft, hop);
    return AUDIO_OK;
}

int audio_stft_get_scratch_size(int n_fft, size_t *bytes) {
    if (!bytes || n_fft <= 0) return AUDIO_FFT_ERROR_PARAM;
    *bytes = (size_t)n_fft * sizeof(float) * 2 + AUDIO_MEM_ALIGN;
    return AUDIO_OK;
}

int audio_stft_init(AudioStft *stft_module, int n_fft, int hop, AudioArena *arena) {
    const int ret = audio_stft_init_args_check(stft_module, n_fft, hop, arena);
    if (ret != AUDIO_OK) {
        return ret;
    }
    memset(stft_module, 0, sizeof(*stft_module));
    stft_module->n_fft = n_fft;
    stft_module->hop = hop;
    stft_module->n_freq = n_fft / 2 + 1;
    stft_module->pad = n_fft / 2;

    /* 分配顺序必须与 audio_stft_size_impl 一致 */
    const size_t ring = (size_t)(n_fft / 2 + 1);
    stft_module->window = (float *)audio_arena_alloc(arena, (size_t)n_fft * sizeof(float));
    stft_module->inring = (float *)audio_arena_alloc(arena, (size_t)n_fft * sizeof(float));
    stft_module->ola = (float *)audio_arena_alloc(arena, (size_t)n_fft * sizeof(float));
    stft_module->env = (float *)audio_arena_alloc(arena, (size_t)n_fft * sizeof(float));
    stft_module->out_buf = (float *)audio_arena_alloc(arena, (size_t)n_fft * sizeof(float));
    stft_module->head_buf = (float *)audio_arena_alloc(arena, ring * sizeof(float));
    stft_module->tail_ring = (float *)audio_arena_alloc(arena, ring * sizeof(float));
    if (!stft_module->window || !stft_module->inring || !stft_module->ola ||
        !stft_module->env || !stft_module->out_buf || !stft_module->head_buf ||
        !stft_module->tail_ring) {
        return AUDIO_FFT_ERROR_MEM;
    }

    for (int n = 0; n < n_fft; ++n)
        stft_module->window[n] = 0.5f - 0.5f * (float)cos(2.0 * AUDIO_STFT_PI * n / n_fft);

    audio_stft_reset(stft_module);
    return AUDIO_OK;
}

void audio_stft_reset(AudioStft *stft_module) {
    if (!stft_module) return;
    stft_module->fed = 0;
    stft_module->frame_idx = 0;
    stft_module->emitted = 0;
    stft_module->in_count = 0;
    stft_module->head_fill = 0;
    stft_module->head_done = 0;
    stft_module->tail_pos = 0;
    stft_module->tail_count = 0;
    if (stft_module->inring) memset(stft_module->inring, 0, (size_t)stft_module->n_fft * sizeof(float));
    if (stft_module->ola) memset(stft_module->ola, 0, (size_t)stft_module->n_fft * sizeof(float));
    if (stft_module->env) memset(stft_module->env, 0, (size_t)stft_module->n_fft * sizeof(float));
    if (stft_module->out_buf) memset(stft_module->out_buf, 0, (size_t)stft_module->n_fft * sizeof(float));
    if (stft_module->head_buf) {
        memset(stft_module->head_buf, 0, (size_t)(stft_module->pad + 1) * sizeof(float));
    }
    if (stft_module->tail_ring) {
        memset(stft_module->tail_ring, 0, (size_t)(stft_module->pad + 1) * sizeof(float));
    }
}

void audio_stft_deinit(AudioStft *stft_module) {
    if (!stft_module) return;
    memset(stft_module, 0, sizeof(*stft_module));
}

/* 分析：input -> common 谱环。每当缓冲中凑满一个完整窗，就产出一帧。 */
int audio_stft_analyze(AudioStft *stft_module, AudioCommon *common_module, float *scratch,
                       const float *input, int count) {
    if (!stft_module || !common_module || !scratch || !input || count < 0) return AUDIO_FFT_ERROR_PARAM;
    if (common_module->n_fft != stft_module->n_fft) return AUDIO_FFT_ERROR_PARAM;
    if (common_module->hop != stft_module->hop) return AUDIO_FFT_ERROR_PARAM;
    if (common_module->n_freq != stft_module->n_freq) return AUDIO_FFT_ERROR_PARAM;

    float *re = scratch;
    float *im = re + stft_module->n_fft;
    const int nfft = stft_module->n_fft;
    const int hop = stft_module->hop;
    const int F = stft_module->n_freq;

    for (int i = 0; i < count; ++i) {
        stft_module->inring[stft_module->fed % nfft] = input[i];
        stft_module->fed++;
        while (stft_module->fed >= stft_module->frame_idx * (long long)hop + nfft) {
            if (common_module->spec_count >= common_module->enc_width) {
                return AUDIO_FFT_ERROR_CAPACITY; /* 上游未及时消费 */
            }
            const long long t = stft_module->frame_idx;
            const long long start = t * (long long)hop;
            for (int k = 0; k < nfft; ++k)
                re[k] = stft_module->inring[(start + k) % nfft] * stft_module->window[k];
            memset(im, 0, (size_t)nfft * sizeof(float));
            audio_fft_radix2(re, im, nfft, 0);

            const int slot = (int)(t % common_module->enc_width);
            float *sr = common_module->spec_re + (size_t)slot * F;
            float *si = common_module->spec_im + (size_t)slot * F;
            for (int f = 0; f < F; ++f) {
                sr[f] = re[f];
                si[f] = im[f];
            }
            common_module->spec_count++;
            common_module->frames_produced = t + 1;
            stft_module->frame_idx++;
        }
    }
    return AUDIO_OK;
}

/* 把 [emitted, upto) 的样本按 p-pad 映射写入 out_buf，并清空对应环形槽位。
 * 前导反射区（p < pad）只清槽位不输出；返回本次产出样本数，溢出返回 AUDIO_FFT_ERROR_CAPACITY。 */
static int audio_stft_emit(AudioStft *stft_module, long long upto) {
    const int nfft = stft_module->n_fft, pad = stft_module->pad;
    int count = 0;
    while (stft_module->emitted < upto) {
        const long long p = stft_module->emitted;
        const int pos = (int)(p % nfft);
        const float e = stft_module->env[pos];
        const float v = e > 1e-8f ? stft_module->ola[pos] / e : 0.0f;
        if (p >= pad) {
            if (count >= nfft) return AUDIO_FFT_ERROR_CAPACITY;
            stft_module->out_buf[count] = v;
            count++;
        }
        stft_module->ola[pos] = 0.0f;
        stft_module->env[pos] = 0.0f;
        stft_module->emitted++;
    }
    return count;
}

int audio_stft_synthesize_frame(AudioStft *stft_module, AudioCommon *common_module,
                                float *scratch, const float *out_re,
                                const float *out_im, long long frame) {
    if (!stft_module || !common_module || !scratch) return AUDIO_FFT_ERROR_PARAM;
    if (!out_re || !out_im) return AUDIO_FFT_ERROR_PARAM;
    if (common_module->n_fft != stft_module->n_fft) return AUDIO_FFT_ERROR_PARAM;
    if (common_module->hop != stft_module->hop) return AUDIO_FFT_ERROR_PARAM;
    if (common_module->n_freq != stft_module->n_freq) return AUDIO_FFT_ERROR_PARAM;

    float *re = scratch;
    float *im = re + stft_module->n_fft;
    const int nfft = stft_module->n_fft, hop = stft_module->hop, F = stft_module->n_freq;

    memset(re, 0, (size_t)nfft * sizeof(float));
    memset(im, 0, (size_t)nfft * sizeof(float));
    for (int f = 0; f < F; ++f) {
        const float a = out_re[f], b = out_im[f];
        re[f] = a;
        im[f] = b;
        if (f > 0 && f < nfft / 2) {
            re[nfft - f] = a;
            im[nfft - f] = -b;
        }
    }
    im[0] = 0.0f;
    im[nfft / 2] = 0.0f;
    audio_fft_radix2(re, im, nfft, 1);

    const long long start = frame * (long long)hop;
    for (int k = 0; k < nfft; ++k) {
        const int pos = (int)((start + k) % nfft);
        stft_module->ola[pos] += re[k] * stft_module->window[k];
        stft_module->env[pos] += stft_module->window[k] * stft_module->window[k];
    }

    return audio_stft_emit(stft_module, start + hop);
}

/* 送入首部反射：padded 0..pad-1 为 in[pad..1]，随后 pad..2*pad 为 in[0..pad]。 */
static int audio_stft_feed_head(AudioStft *stft_module, AudioCommon *common_module,
                                float *scratch) {
    const int pad = stft_module->pad;
    for (int j = pad; j >= 1; --j) {
        const int ret = audio_stft_analyze(stft_module, common_module, scratch,
                                           &stft_module->head_buf[j], 1);
        if (ret != AUDIO_OK) {
            return ret;
        }
    }
    for (int j = 0; j <= pad; ++j) {
        const int ret = audio_stft_analyze(stft_module, common_module, scratch,
                                           &stft_module->head_buf[j], 1);
        if (ret != AUDIO_OK) {
            return ret;
        }
    }
    return AUDIO_OK;
}

/* 记录最近 pad+1 个样本，供尾部反射使用。 */
static void audio_stft_tail_push(AudioStft *stft_module, float sample) {
    const int cap = stft_module->pad + 1;
    stft_module->tail_ring[stft_module->tail_pos] = sample;
    stft_module->tail_pos = (stft_module->tail_pos + 1) % cap;
    if (stft_module->tail_count < cap) stft_module->tail_count++;
}

int audio_fft_apply(AudioStft *stft_module, AudioCommon *common_module, float *scratch,
                    const float *input, int n_samples) {
    if (!stft_module || !common_module || !scratch || !input) return AUDIO_FFT_ERROR_PARAM;
    if (n_samples <= 0 || n_samples > stft_module->hop) return AUDIO_FFT_ERROR_PARAM;
    if (common_module->input_done) return AUDIO_FFT_ERROR_STATE; /* 已进入冲刷阶段，不再接收输入 */

    const int head_target = stft_module->pad + 1;
    for (int i = 0; i < n_samples; ++i) {
        const float sample = input[i];
        audio_stft_tail_push(stft_module, sample);
        stft_module->in_count++;
        if (stft_module->head_done) {
            const int ret = audio_stft_analyze(stft_module, common_module, scratch, &sample, 1);
            if (ret != AUDIO_OK) {
                return ret;
            }
            continue;
        }
        stft_module->head_buf[stft_module->head_fill] = sample;
        stft_module->head_fill++;
        if (stft_module->head_fill < head_target) continue;
        stft_module->head_done = 1;
        const int head_ret = audio_stft_feed_head(stft_module, common_module, scratch);
        if (head_ret != AUDIO_OK) {
            return head_ret;
        }
    }
    return AUDIO_OK;
}

int audio_fft_flush(AudioStft *stft_module, AudioCommon *common_module, float *scratch) {
    if (!stft_module || !common_module || !scratch) return AUDIO_FFT_ERROR_PARAM;
    if (common_module->input_done) return AUDIO_OK;
    if (!stft_module->head_done) return AUDIO_FFT_ERROR_STATE; /* 正式样本不足 pad+1，无法反射 */
    if (stft_module->tail_count < stft_module->pad + 1) return AUDIO_FFT_ERROR_STATE;

    /* 尾部反射：in[n-2], in[n-3], ..., in[n-1-pad]（从最近样本往前取 pad 个） */
    const int cap = stft_module->pad + 1;
    for (int j = 1; j <= stft_module->pad; ++j) {
        const int idx = (stft_module->tail_pos - 1 - j + 2 * cap) % cap;
        const int ret = audio_stft_analyze(stft_module, common_module, scratch,
                                           &stft_module->tail_ring[idx], 1);
        if (ret != AUDIO_OK) {
            return ret;
        }
    }
    common_module->input_done = 1;
    return AUDIO_OK;
}

/* 合成一帧并把本帧产出拷到 out；同时把产出区间登记给 AGC。 */
static int audio_ifft_synth_tick(AudioStft *stft_module, AudioCommon *common_module,
                                 float *scratch, float *out, int out_cap) {
    const long long t = common_module->synth_frame;
    const int k = (int)(t % common_module->block_frames);
    const size_t offset = (size_t)k * common_module->n_freq;
    const int count = audio_stft_synthesize_frame(stft_module, common_module, scratch,
                                                  common_module->out_re + offset,
                                                  common_module->out_im + offset, t);
    if (count < 0) {
        return count;
    }
    if (count > out_cap) return AUDIO_FFT_ERROR_CAPACITY;
    common_module->agc_from = 0;
    common_module->agc_to = count;
    common_module->agc_vad = common_module->vad_frame[k];
    common_module->synth_frame++;
    memcpy(out, stft_module->out_buf, (size_t)count * sizeof(float));
    return count;
}

/* 全部帧合成完后，补齐最后一帧 OLA 内尚未输出的样本。 */
static int audio_ifft_tail_tick(AudioStft *stft_module, AudioCommon *common_module,
                                float *out, int out_cap) {
    const long long limit = (long long)stft_module->pad + stft_module->in_count;
    if (stft_module->emitted >= limit) return 0;
    const int count = audio_stft_emit(stft_module, limit);
    if (count < 0) {
        return count;
    }
    if (count > out_cap) return AUDIO_FFT_ERROR_CAPACITY;
    common_module->agc_from = 0;
    common_module->agc_to = count;
    common_module->agc_vad = common_module->vad;
    memcpy(out, stft_module->out_buf, (size_t)count * sizeof(float));
    return count;
}

int audio_ifft_apply(AudioStft *stft_module, AudioCommon *common_module, float *scratch,
                     float *out, int out_cap) {
    if (!stft_module || !common_module || !scratch || !out || out_cap <= 0) {
        return AUDIO_FFT_ERROR_PARAM;
    }

    /* 有一帧降噪谱就合成一帧 */
    if (common_module->synth_frame < common_module->ready_frames) {
        return audio_ifft_synth_tick(stft_module, common_module, scratch, out, out_cap);
    }
    if (!common_module->input_done) return 0;
    if (common_module->synth_frame < common_module->frames_produced) return 0;
    return audio_ifft_tail_tick(stft_module, common_module, out, out_cap);
}
