#include "audio_fft_stft.h"

#include <math.h>
#include <string.h>

#include "audio_fft_core.h"

#define AUDIO_STFT_PI 3.14159265358979323846

/* 判断 STFT 参数是否合法，并返回 0/-1。 */
static int audio_stft_param_check(int n_fft, int hop, int max_samples) {
    if (n_fft <= 0 || (n_fft & (n_fft - 1)) != 0) return -1;
    if (hop <= 0 || hop > n_fft) return -1;
    if (max_samples <= n_fft / 2) return -1;
    return 0;
}

/* get_size 入参保护：输出指针非空且 STFT 参数合法。 */
static int audio_stft_get_size_args_check(int n_fft, int hop, int max_samples, const size_t *bytes) {
    if (!bytes) return -1;
    return audio_stft_param_check(n_fft, hop, max_samples);
}

/* get_scratch_size 入参保护。 */
static int audio_stft_scratch_args_check(int n_fft, int hop, int max_samples, const size_t *bytes) {
    if (!bytes) return -1;
    return audio_stft_param_check(n_fft, hop, max_samples);
}

/* init 入参保护：句柄/内存池非空且 STFT 参数合法。 */
static int audio_stft_init_args_check(const AudioStft *st, int n_fft, int hop,
                                      int max_samples, const AudioArena *arena) {
    if (!st || !arena) return -1;
    return audio_stft_param_check(n_fft, hop, max_samples);
}

/* process/synthesize 入参保护：句柄与共享上下文的参数必须匹配。 */
static int audio_stft_common_check(const AudioStft *st, const AudioCommon *common,
                                   const float *scratch) {
    if (!st || !common || !scratch || !st->window) return -1;
    if (common->n_fft != st->n_fft || common->hop != st->hop || common->n_freq != st->n_freq) {
        return -1;
    }
    return 0;
}

/* 常驻内存：仅 hann 窗。分配顺序与 audio_stft_init 一致。 */
static size_t audio_stft_size_impl(int n_fft) {
    size_t used = 0;
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + (size_t)n_fft * sizeof(float); /* window */
    return audio_mem_align_up(used, AUDIO_MEM_ALIGN);
}

/* 临时工作区布局（按最大采样点数预留）：
 *   acc|xp  time_len 个 float   （分析用 xp，合成用 acc，二者时间上不重叠）
 *   env     time_len 个 float
 *   re      n_fft    个 float
 *   im      n_fft    个 float */
static size_t audio_stft_scratch_size_impl(int n_fft, int max_samples) {
    const int pad = n_fft / 2;
    const size_t time_len = (size_t)max_samples + (size_t)2 * pad;
    size_t used = 0;
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + time_len * sizeof(float);      /* acc/xp */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + time_len * sizeof(float);      /* env */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + (size_t)n_fft * sizeof(float); /* re */
    used = audio_mem_align_up(used, AUDIO_MEM_ALIGN) + (size_t)n_fft * sizeof(float); /* im */
    return audio_mem_align_up(used, AUDIO_MEM_ALIGN);
}

int audio_stft_get_size(int n_fft, int hop, int max_samples, size_t *bytes) {
    if (audio_stft_get_size_args_check(n_fft, hop, max_samples, bytes) != 0) return -1;
    (void)hop;
    *bytes = audio_stft_size_impl(n_fft);
    return 0;
}

int audio_stft_get_scratch_size(int n_fft, int hop, int max_samples, size_t *bytes) {
    if (audio_stft_scratch_args_check(n_fft, hop, max_samples, bytes) != 0) return -1;
    (void)hop;
    *bytes = audio_stft_scratch_size_impl(n_fft, max_samples);
    return 0;
}

int audio_stft_init(AudioStft *st, int n_fft, int hop, int max_samples, AudioArena *arena) {
    if (audio_stft_init_args_check(st, n_fft, hop, max_samples, arena) != 0) return -1;
    memset(st, 0, sizeof(*st));
    st->n_fft = n_fft;
    st->hop = hop;
    st->n_freq = n_fft / 2 + 1;
    st->max_samples = max_samples;

    /* 分配顺序必须与 audio_stft_size_impl 保持一致 */
    st->window = (float *)audio_arena_alloc(arena, (size_t)n_fft * sizeof(float));
    if (!st->window) return -1;

    for (int n = 0; n < n_fft; ++n)
        st->window[n] = 0.5f - 0.5f * (float)cos(2.0 * AUDIO_STFT_PI * n / n_fft);
    return 0;
}

void audio_stft_deinit(AudioStft *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
}

int audio_stft_num_frames(const AudioStft *st, int n_samples) {
    if (!st || st->hop <= 0) return 0;
    return 1 + n_samples / st->hop;
}

/* 分析：in -> common->spec_re/spec_im，细节（窗长/帧移/反射填充）全部内部处理。 */
int audio_stft_process(AudioStft *st, AudioCommon *common, float *scratch,
                       const float *in, int n_samples) {
    if (audio_stft_common_check(st, common, scratch) != 0 || !in) return -1;
    if (!common->spec_re || !common->spec_im) return -1;

    const int nfft = st->n_fft, hop = st->hop, F = st->n_freq;
    const int pad = nfft / 2;
    if (n_samples <= pad || n_samples > st->max_samples) return -1;
    const int T = audio_stft_num_frames(st, n_samples);
    if (T <= 0 || T > common->max_frames) return -1;

    /* scratch 切分：xp 复用 acc 区域（分析与合成不同时进行） */
    const size_t time_len = (size_t)n_samples + (size_t)2 * pad;
    float *xp = scratch;
    float *re = xp + time_len;
    float *im = re + nfft;

    float *sre = common->spec_re, *sim = common->spec_im;
    const float *window = st->window;

    /* 反射填充，与 torch.stft(center=True, pad_mode='reflect') 一致 */
    for (int i = 0; i < pad; ++i) xp[i] = in[pad - i];
    memcpy(xp + pad, in, (size_t)n_samples * sizeof(float));
    for (int j = 0; j < pad; ++j) xp[pad + n_samples + j] = in[n_samples - 2 - j];

    for (int t = 0; t < T; ++t) {
        const float *src = xp + (size_t)t * hop;
        for (int n = 0; n < nfft; ++n) {
            re[n] = src[n] * window[n];
            im[n] = 0.0f;
        }
        audio_fft_radix2(re, im, nfft, 0);
        for (int f = 0; f < F; ++f) {
            size_t idx = (size_t)t * F + f;
            sre[idx] = re[f];
            sim[idx] = im[f];
        }
    }
    common->cur_frames = T;
    return 0;
}

/* 合成：common->out_re/out_im -> out。 */
int audio_stft_synthesize(AudioStft *st, AudioCommon *common, float *scratch,
                          int n_samples, float *out) {
    if (audio_stft_common_check(st, common, scratch) != 0) return -1;
    if (!common->out_re || !common->out_im || !out) return -1;

    const int nfft = st->n_fft, hop = st->hop, F = st->n_freq;
    const int pad = nfft / 2;
    if (n_samples <= pad || n_samples > st->max_samples) return -1;
    const int T = audio_stft_num_frames(st, n_samples);
    if (T <= 0 || T > common->max_frames || T != common->cur_frames) return -1;

    /* scratch 切分：acc / env / re / im（与 get_scratch_size 布局一致） */
    const size_t time_len = (size_t)n_samples + (size_t)2 * pad;
    float *acc = scratch;
    float *env = acc + time_len;
    float *re = env + time_len;
    float *im = re + nfft;

    const float *sre = common->out_re, *sim = common->out_im;
    const float *window = st->window;

    memset(acc, 0, time_len * sizeof(float));
    memset(env, 0, time_len * sizeof(float));
    for (int t = 0; t < T; ++t) {
        float *e = env + (size_t)t * hop;
        for (int n = 0; n < nfft; ++n) e[n] += window[n] * window[n];
    }
    for (int t = 0; t < T; ++t) {
        memset(re, 0, (size_t)nfft * sizeof(float));
        memset(im, 0, (size_t)nfft * sizeof(float));
        for (int f = 0; f < F; ++f) {
            size_t sidx = (size_t)t * F + f;
            float a = sre[sidx];
            float b = sim[sidx];
            re[f] = a;
            im[f] = b;
            if (f > 0 && f < nfft / 2) {
                re[nfft - f] = a;
                im[nfft - f] = -b;
            }
        }
        im[0] = 0.0f;
        if (F - 1 == nfft / 2) im[nfft / 2] = 0.0f;
        audio_fft_radix2(re, im, nfft, 1);
        float *dst = acc + (size_t)t * hop;
        for (int n = 0; n < nfft; ++n) dst[n] += re[n] * window[n];
    }
    for (int i = 0; i < n_samples; ++i) {
        float d = env[pad + i];
        out[i] = d > 1e-8f ? acc[pad + i] / d : 0.0f;
    }
    return 0;
}
