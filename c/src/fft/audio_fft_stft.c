#include "audio_fft_stft.h"

#include <math.h>
#include <string.h>

#include "audio_fft_core.h"

#define AUDIO_STFT_PI 3.14159265358979323846

/* 参数合法性：n_fft 为 2 的幂，hop 不超过窗长。 */
static int audio_stft_param_check(int n_fft, int hop) {
    if (n_fft <= 0 || (n_fft & (n_fft - 1)) != 0) return -1;
    if (hop <= 0 || hop > n_fft) return -1;
    return 0;
}

static int audio_stft_get_size_args_check(int n_fft, int hop, const size_t *bytes) {
    if (!bytes) return -1;
    return audio_stft_param_check(n_fft, hop);
}

static int audio_stft_init_args_check(const AudioStft *st, int n_fft, int hop,
                                      const AudioArena *arena) {
    if (!st || !arena) return -1;
    return audio_stft_param_check(n_fft, hop);
}

/* 常驻内存：window / inring / ola / env 各 n_fft 个 float。 */
static size_t audio_stft_size_impl(int n_fft) {
    size_t used = 0;
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + (size_t)n_fft * sizeof(float);
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + (size_t)n_fft * sizeof(float);
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + (size_t)n_fft * sizeof(float);
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + (size_t)n_fft * sizeof(float);
    return audio_mem_align_up(used, AUDIO_MEM_ALIGN);
}

int audio_stft_get_size(int n_fft, int hop, size_t *bytes) {
    if (audio_stft_get_size_args_check(n_fft, hop, bytes) != 0) return -1;
    *bytes = audio_stft_size_impl(n_fft);
    return 0;
}

int audio_stft_get_scratch_size(int n_fft, size_t *bytes) {
    if (!bytes || n_fft <= 0) return -1;
    *bytes = (size_t)n_fft * sizeof(float) * 2 + AUDIO_MEM_ALIGN;
    return 0;
}

int audio_stft_init(AudioStft *st, int n_fft, int hop, AudioArena *arena) {
    if (audio_stft_init_args_check(st, n_fft, hop, arena) != 0) return -1;
    memset(st, 0, sizeof(*st));
    st->n_fft = n_fft;
    st->hop = hop;
    st->n_freq = n_fft / 2 + 1;
    st->pad = n_fft / 2;

    /* 分配顺序必须与 audio_stft_size_impl 一致 */
    st->window = (float *)audio_arena_alloc(arena, (size_t)n_fft * sizeof(float));
    st->inring = (float *)audio_arena_alloc(arena, (size_t)n_fft * sizeof(float));
    st->ola = (float *)audio_arena_alloc(arena, (size_t)n_fft * sizeof(float));
    st->env = (float *)audio_arena_alloc(arena, (size_t)n_fft * sizeof(float));
    if (!st->window || !st->inring || !st->ola || !st->env) return -1;

    for (int n = 0; n < n_fft; ++n)
        st->window[n] = 0.5f - 0.5f * (float)cos(2.0 * AUDIO_STFT_PI * n / n_fft);

    audio_stft_reset(st);
    return 0;
}

void audio_stft_reset(AudioStft *st) {
    if (!st) return;
    st->fed = 0;
    st->frame_idx = 0;
    st->emitted = 0;
    if (st->inring) memset(st->inring, 0, (size_t)st->n_fft * sizeof(float));
    if (st->ola) memset(st->ola, 0, (size_t)st->n_fft * sizeof(float));
    if (st->env) memset(st->env, 0, (size_t)st->n_fft * sizeof(float));
}

void audio_stft_deinit(AudioStft *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
}

/* 分析：in -> common 谱环。每当缓冲中凑满一个完整窗，就产出一帧。 */
int audio_stft_analyze(AudioStft *st, AudioCommon *c, float *scratch,
                       const float *in, int n) {
    if (!st || !c || !scratch || !in || n < 0) return -1;
    if (c->n_fft != st->n_fft || c->hop != st->hop || c->n_freq != st->n_freq) return -1;

    float *re = scratch;
    float *im = re + st->n_fft;
    const int nfft = st->n_fft, hop = st->hop, F = st->n_freq;

    for (int i = 0; i < n; ++i) {
        st->inring[st->fed % nfft] = in[i];
        st->fed++;
        while (st->fed >= st->frame_idx * (long long)hop + nfft) {
            if (c->spec_count >= c->enc_width) return -1; /* 上游未及时消费 */
            const long long t = st->frame_idx;
            const long long start = t * (long long)hop;
            for (int k = 0; k < nfft; ++k)
                re[k] = st->inring[(start + k) % nfft] * st->window[k];
            memset(im, 0, (size_t)nfft * sizeof(float));
            audio_fft_radix2(re, im, nfft, 0);

            const int slot = (int)(t % c->enc_width);
            float *sr = c->spec_re + (size_t)slot * F;
            float *si = c->spec_im + (size_t)slot * F;
            for (int f = 0; f < F; ++f) {
                sr[f] = re[f];
                si[f] = im[f];
            }
            c->spec_count++;
            c->frames_produced = t + 1;
            st->frame_idx++;
        }
    }
    return 0;
}

/* 把 [emitted, upto) 的样本按 p-pad 映射写入 out，并清空对应环形槽位。 */
static void audio_stft_emit(AudioStft *st, long long upto, float *out, int n_out) {
    const int nfft = st->n_fft, pad = st->pad;
    while (st->emitted < upto) {
        const long long p = st->emitted;
        const int pos = (int)(p % nfft);
        const float e = st->env[pos];
        const float v = e > 1e-8f ? st->ola[pos] / e : 0.0f;
        const long long oi = p - pad;
        if (oi >= 0 && oi < n_out) out[oi] = v;
        st->ola[pos] = 0.0f;
        st->env[pos] = 0.0f;
        st->emitted++;
    }
}

int audio_stft_synthesize_frame(AudioStft *st, AudioCommon *c, float *scratch,
                                const float *out_re, const float *out_im,
                                long long frame, float *out, int n_out) {
    if (!st || !c || !scratch || !out_re || !out_im || !out || n_out < 0) return -1;
    if (c->n_fft != st->n_fft || c->hop != st->hop || c->n_freq != st->n_freq) return -1;

    float *re = scratch;
    float *im = re + st->n_fft;
    const int nfft = st->n_fft, hop = st->hop, F = st->n_freq;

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
        st->ola[pos] += re[k] * st->window[k];
        st->env[pos] += st->window[k] * st->window[k];
    }

    audio_stft_emit(st, start + hop, out, n_out);
    return 0;
}

int audio_stft_flush(AudioStft *st, float *out, int n_out) {
    if (!st || !out || n_out <= 0) return -1;
    audio_stft_emit(st, (long long)st->pad + n_out, out, n_out);
    return 0;
}
