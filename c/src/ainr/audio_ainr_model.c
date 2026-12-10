#include "audio_ainr_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AUDIO_AINR_MAGIC 0x324E4644u /* 'DFN2' */
#define AUDIO_AINR_VERSION 2

/* 参数包头部。字段顺序与 Python export_dfn.write_bin 完全一致。 */
typedef struct {
    int n_conv, n_gru, groups, hidden, bands, df_order, df_bins;
    int n_fft, hop, n_freq, max_frames, n_lut;
    float norm_mean, norm_std, in_scale, mask_scale, df_scale, erb_eps;
} AudioAinrHead;

/* 前向临时区布局（指针全部指向调用方 scratch 内部）。 */
typedef struct {
    int8_t *f0, *f1, *f2, *f3;
    int8_t *dec0, *dec1, *dec2, *dec3;
    int8_t *mask;
    int8_t *dfc;
    float *mask_lin;
    int8_t *xin, *hstate;
    int8_t *zbuf, *rbuf, *rhbuf, *nbuf, *cat, *dfx, *dfy;
} AudioDfnScratch;

/* 从文件读取固定字节数，成功返回 0。 */
static int rd(FILE *f, void *buf, size_t bytes) {
    return fread(buf, 1, bytes, f) == bytes ? 0 : -1;
}

/* 对齐累加：与 audio_arena_alloc 的 16 字节对齐规则保持一致。 */
static size_t add_alloc(size_t used, size_t bytes) {
    return audio_mem_align_up(used, AUDIO_MEM_ALIGN) + bytes;
}

static int out_dim(int in, int k, int pad, int stride) {
    return (in + 2 * pad - k) / stride + 1;
}

static inline int clamp_q(int v) {
    if (v > 127) return 127;
    if (v < -127) return -127;
    return v;
}

/* ---------------- 参数保护性校验 ---------------- */

static int audio_ainr_get_size_args_check(const char *path, int max_samples, const size_t *bytes) {
    if (!path || path[0] == '\0' || !bytes || max_samples <= 0) return -1;
    return 0;
}

static int audio_ainr_init_args_check(const AudioAinrModel *m, const char *path,
                                      int max_samples, const AudioArena *arena) {
    if (!m || !path || path[0] == '\0' || !arena || max_samples <= 0) return -1;
    return 0;
}

static int audio_ainr_process_args_check(const AudioAinrModel *m, const AudioCommon *common,
                                         const float *scratch) {
    if (!m || !common || !scratch) return -1;
    if (!common->spec_re || !common->spec_im || !common->out_re || !common->out_im) return -1;
    if (common->n_freq != m->n_freq) return -1;
    if (common->cur_frames <= 0 || common->cur_frames > common->max_frames) return -1;
    if (!m->conv || !m->gru || !m->erb_M || !m->erb_col || !m->luts || !m->df.w) return -1;
    return 0;
}

static int audio_ainr_scratch_args_check(const AudioAinrMeta *meta, const size_t *bytes) {
    if (!meta || !bytes) return -1;
    if (meta->bands <= 0 || meta->n_freq <= 0 || meta->max_frames <= 0) return -1;
    if (meta->scratch_bytes == 0) return -1;
    return 0;
}

/* ---------------- scratch 布局 ---------------- */

static size_t scratch_layout(const AudioDfnDims *d, int T, uint8_t *base, AudioDfnScratch *s) {
    size_t used = 0;
#define ALLOC(field, bytes)                                                   \
    do {                                                                      \
        used = audio_mem_align_up(used, AUDIO_MEM_ALIGN);                     \
        if (base) s->field = (void *)(base + used);                           \
        used += (size_t)(bytes);                                              \
    } while (0)

    ALLOC(f0, (size_t)d->bands * T);
    ALLOC(f1, (size_t)d->enc_ch[0] * d->enc_f[0] * T);
    ALLOC(f2, (size_t)d->enc_ch[1] * d->enc_f[1] * T);
    ALLOC(f3, (size_t)d->enc_ch[2] * d->enc_f[2] * T);
    ALLOC(dec0, (size_t)d->groups * d->hidden * T);
    ALLOC(dec1, (size_t)d->dec_ch[0] * d->dec_f[0] * T);
    ALLOC(dec2, (size_t)d->dec_ch[1] * d->dec_f[1] * T);
    ALLOC(dec3, (size_t)d->dec_ch[2] * d->dec_f[2] * T);
    ALLOC(mask, (size_t)d->bands * T);
    ALLOC(dfc, (size_t)d->df_cout * T);
    ALLOC(mask_lin, (size_t)d->n_freq * T * sizeof(float));
    ALLOC(xin, (size_t)d->groups * d->cmax);
    ALLOC(hstate, (size_t)d->n_layers * d->groups * d->hidden);
    ALLOC(zbuf, (size_t)d->hidden);
    ALLOC(rbuf, (size_t)d->hidden);
    ALLOC(rhbuf, (size_t)d->hidden);
    ALLOC(nbuf, (size_t)d->hidden);
    ALLOC(cat, (size_t)d->cmax + d->hidden);
    ALLOC(dfx, (size_t)d->groups * d->hidden);
    ALLOC(dfy, (size_t)d->df_cout);
#undef ALLOC
    return audio_mem_align_up(used, AUDIO_MEM_ALIGN);
}

/* ---------------- 参数包解析 ---------------- */

static int read_head(FILE *f, AudioAinrHead *h) {
    uint32_t magic;
    int32_t ver;
    int32_t hdr[12];
    float fs[6];
    if (rd(f, &magic, 4) || rd(f, &ver, 4)) return -1;
    if (magic != AUDIO_AINR_MAGIC || ver != AUDIO_AINR_VERSION) return -1;
    if (rd(f, hdr, sizeof(hdr)) || rd(f, fs, sizeof(fs))) return -1;
    h->n_conv = hdr[0];
    h->n_gru = hdr[1];
    h->groups = hdr[2];
    h->hidden = hdr[3];
    h->bands = hdr[4];
    h->df_order = hdr[5];
    h->df_bins = hdr[6];
    h->n_fft = hdr[7];
    h->hop = hdr[8];
    h->n_freq = hdr[9];
    h->max_frames = hdr[10];
    h->n_lut = hdr[11];
    h->norm_mean = fs[0];
    h->norm_std = fs[1];
    h->in_scale = fs[2];
    h->mask_scale = fs[3];
    h->df_scale = fs[4];
    h->erb_eps = fs[5];

    if (h->n_conv < 1 || h->n_gru < 1 || h->groups < 1 || h->hidden < 1) return -1;
    if (h->bands < 1 || h->df_order < 1 || h->df_bins < 1 || h->n_lut < 1) return -1;
    if (h->n_fft <= 0 || h->hop <= 0 || h->n_freq != h->n_fft / 2 + 1) return -1;
    if (h->n_gru % h->groups != 0) return -1;
    if (h->df_bins > h->n_freq) return -1;
    if (h->norm_std <= 0.0f || h->in_scale <= 0.0f || h->mask_scale <= 0.0f ||
        h->df_scale <= 0.0f || h->erb_eps <= 0.0f) {
        return -1;
    }
    return 0;
}

typedef struct {
    int cout, cin, kh, kw, pad_h, pad_w, sh, sw, up, act_lut;
    float sw_w, s_in, s_q, s_out;
} ConvMeta;

static int read_conv_meta(FILE *f, ConvMeta *c) {
    int32_t a[10];
    float b[4];
    if (rd(f, a, sizeof(a)) || rd(f, b, sizeof(b))) return -1;
    c->cout = a[0]; c->cin = a[1]; c->kh = a[2]; c->kw = a[3];
    c->pad_h = a[4]; c->pad_w = a[5]; c->sh = a[6]; c->sw = a[7];
    c->up = a[8]; c->act_lut = a[9];
    c->sw_w = b[0]; c->s_in = b[1]; c->s_q = b[2]; c->s_out = b[3];
    if (c->cout <= 0 || c->cin <= 0 || c->kh <= 0 || c->kw <= 0) return -1;
    if (c->sh <= 0 || c->sw <= 0 || c->sw_w <= 0.0f || c->s_in <= 0.0f ||
        c->s_q <= 0.0f || c->s_out <= 0.0f) {
        return -1;
    }
    if (c->act_lut < 0) return -1;
    return 0;
}

/* 扫描参数包：测量常驻内存，并推导 dims 与 scratch 大小。
 * 不写入任何内存，只读文件 + fseek。 */
static int scan_measure(FILE *f, const AudioAinrHead *h, int T, size_t *out_used,
                        AudioDfnDims *dims, size_t *out_scratch) {
    size_t used = 0;
    used = add_alloc(used, (size_t)h->n_conv * sizeof(AudioAinrConv));
    used = add_alloc(used, (size_t)h->n_gru * sizeof(AudioAinrGRU));
    used = add_alloc(used, (size_t)h->bands * h->n_freq * sizeof(float));
    used = add_alloc(used, (size_t)h->n_freq * sizeof(float));
    used = add_alloc(used, (size_t)h->n_lut * 256);

    if (fseek(f, (long)((size_t)h->bands * h->n_freq * sizeof(float) +
                        (size_t)h->n_freq * sizeof(float)), SEEK_CUR) != 0) {
        return -1;
    }
    for (int i = 0; i < h->n_lut; ++i) {
        int32_t act;
        float sc[2];
        if (rd(f, &act, 4) || rd(f, sc, sizeof(sc))) return -1;
        if (fseek(f, 256, SEEK_CUR) != 0) return -1;
    }

    dims->bands = h->bands;
    dims->n_freq = h->n_freq;
    dims->groups = h->groups;
    dims->hidden = h->hidden;
    dims->n_layers = h->n_gru / h->groups;

    int maxch = 1;
    for (int i = 0; i < h->n_conv; ++i) {
        ConvMeta c;
        if (read_conv_meta(f, &c) != 0) return -1;
        int inH;
        if (i == 0) inH = h->bands;
        else if (i < 3) inH = dims->enc_f[i - 1];
        else if (i == 3) inH = dims->enc_f[2];
        else if (i < 6) inH = dims->dec_f[i - 4];
        else inH = dims->dec_f[2];
        int hin = c.up ? inH * 2 : inH;
        int outH = out_dim(hin, c.kh, c.pad_h, c.sh);
        if (outH <= 0 || inH <= 0) return -1;
        if (i < 3) { dims->enc_ch[i] = c.cout; dims->enc_f[i] = outH; }
        else if (i < 6) { dims->dec_ch[i - 3] = c.cout; dims->dec_f[i - 3] = outH; }
        else dims->mask_f = outH;
        if (c.cout > maxch) maxch = c.cout;

        size_t wb = (size_t)c.cout * c.cin * c.kh * c.kw;
        used = add_alloc(used, wb);
        used = add_alloc(used, (size_t)c.cout * sizeof(int32_t));
        if (fseek(f, (long)(wb + (size_t)c.cout * sizeof(int32_t)), SEEK_CUR) != 0) return -1;
    }
    if (h->n_conv < 7) return -1;
    dims->df_cout = 2 * h->df_order * h->df_bins;
    int cpg = dims->enc_ch[2] / h->groups;
    if (cpg <= 0 || dims->enc_f[2] <= 0) return -1;
    dims->cmax = cpg * dims->enc_f[2];
    if (dims->hidden > dims->cmax) dims->cmax = dims->hidden;
    if (dims->groups * dims->hidden != cpg * dims->enc_f[2]) return -1;
    if (dims->mask_f != h->bands) return -1;

    for (int i = 0; i < h->n_gru; ++i) {
        int32_t a[4];
        float b[7];
        if (rd(f, a, sizeof(a)) || rd(f, b, sizeof(b))) return -1;
        int cin = a[0], hidden = a[1];
        if (cin <= 0 || hidden != h->hidden) return -1;
        size_t cat = (size_t)cin + hidden;
        size_t wzr = (size_t)(2 * hidden) * cat;
        size_t wnn = (size_t)hidden * cat;
        used = add_alloc(used, wzr);
        used = add_alloc(used, (size_t)(2 * hidden) * sizeof(int32_t));
        used = add_alloc(used, wnn);
        used = add_alloc(used, (size_t)hidden * sizeof(int32_t));
        if (fseek(f, (long)(wzr + (size_t)(2 * hidden) * 4 + wnn +
                            (size_t)hidden * 4), SEEK_CUR) != 0) {
            return -1;
        }
    }

    {
        int32_t a[2];
        float b[3];
        if (rd(f, a, sizeof(a)) || rd(f, b, sizeof(b))) return -1;
        if (a[0] != dims->df_cout || a[1] != dims->groups * dims->hidden) return -1;
        size_t wb = (size_t)a[0] * a[1];
        used = add_alloc(used, wb);
        used = add_alloc(used, (size_t)a[0] * sizeof(int32_t));
    }

    AudioDfnScratch dummy;
    *out_scratch = scratch_layout(dims, T, NULL, &dummy);
    *out_used = audio_mem_align_up(used, AUDIO_MEM_ALIGN);
    return 0;
}

int audio_ainr_get_size(const char *path, int max_samples, AudioAinrMeta *meta, size_t *bytes) {
    if (audio_ainr_get_size_args_check(path, max_samples, bytes) != 0) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open model: %s\n", path);
        return -1;
    }
    AudioAinrHead h;
    if (read_head(f, &h) != 0) {
        fprintf(stderr, "bad model header\n");
        fclose(f);
        return -1;
    }
    const int T = 1 + max_samples / h.hop;
    AudioDfnDims dims;
    memset(&dims, 0, sizeof(dims));
    size_t used = 0, scratch = 0;
    if (scan_measure(f, &h, T, &used, &dims, &scratch) != 0) {
        fprintf(stderr, "truncated model file\n");
        fclose(f);
        return -1;
    }
    fclose(f);

    int maxch = 1;
    for (int i = 0; i < 3; ++i) {
        if (dims.enc_ch[i] > maxch) maxch = dims.enc_ch[i];
        if (dims.dec_ch[i] > maxch) maxch = dims.dec_ch[i];
    }
    if (meta) {
        meta->n_conv = h.n_conv;
        meta->n_gru = h.n_gru;
        meta->groups = h.groups;
        meta->hidden = h.hidden;
        meta->bands = h.bands;
        meta->df_order = h.df_order;
        meta->df_bins = h.df_bins;
        meta->n_fft = h.n_fft;
        meta->hop = h.hop;
        meta->n_freq = h.n_freq;
        meta->max_frames = T;
        meta->channels = maxch;
        meta->bytes = used;
        meta->scratch_bytes = scratch;
    }
    *bytes = used;
    return 0;
}

int audio_ainr_get_scratch_size(const AudioAinrMeta *meta, size_t *bytes) {
    if (audio_ainr_scratch_args_check(meta, bytes) != 0) return -1;
    *bytes = meta->scratch_bytes;
    return 0;
}

/* ---------------- 加载 ---------------- */

static int load_conv(FILE *f, AudioAinrConv *L, AudioArena *arena, const int8_t *luts,
                     size_t lut_count) {
    ConvMeta c;
    if (read_conv_meta(f, &c) != 0) return -1;
    if (c.act_lut < 0 || (size_t)c.act_lut >= lut_count) return -1;
    L->cout = c.cout; L->cin = c.cin; L->kh = c.kh; L->kw = c.kw;
    L->pad_h = c.pad_h; L->pad_w = c.pad_w;
    L->stride_h = c.sh; L->stride_w = c.sw;
    L->up = c.up; L->act_lut = c.act_lut;
    L->sw = c.sw_w; L->s_in = c.s_in; L->s_q = c.s_q; L->s_out = c.s_out;
    L->mult = c.sw_w * c.s_in / c.s_q;
    L->lut = luts + (size_t)c.act_lut * 256;

    size_t nw = (size_t)c.cout * c.cin * c.kh * c.kw;
    L->w = (int8_t *)audio_arena_alloc(arena, nw);
    L->bias = (int32_t *)audio_arena_alloc(arena, (size_t)c.cout * sizeof(int32_t));
    if (!L->w || !L->bias) return -1;
    if (rd(f, L->w, nw) || rd(f, L->bias, (size_t)c.cout * sizeof(int32_t))) return -1;
    return 0;
}

static int load_gru(FILE *f, AudioAinrGRU *G, AudioArena *arena, const int8_t *luts,
                    size_t lut_count) {
    int32_t a[4];
    float b[7];
    if (rd(f, a, sizeof(a)) || rd(f, b, sizeof(b))) return -1;
    G->cin = a[0];
    G->hidden = a[1];
    int lut_sig = a[2], lut_tanh = a[3];
    if (G->cin <= 0 || G->hidden <= 0) return -1;
    if (lut_sig < 0 || (size_t)lut_sig >= lut_count ||
        lut_tanh < 0 || (size_t)lut_tanh >= lut_count) {
        return -1;
    }
    G->sw_zr = b[0]; G->sw_n = b[1]; G->s_g = b[2]; G->s_zr = b[3];
    G->s_gate = b[4]; G->s_npre = b[5]; G->s_n = b[6];
    if (G->s_zr <= 0.0f || G->s_npre <= 0.0f || G->s_g <= 0.0f) return -1;
    G->mult_zr = G->sw_zr * G->s_g / G->s_zr;
    G->mult_n = G->sw_n * G->s_g / G->s_npre;
    G->n_scale = G->s_n / G->s_g;
    G->lut_sig = luts + (size_t)lut_sig * 256;
    G->lut_tanh = luts + (size_t)lut_tanh * 256;

    size_t cat = (size_t)G->cin + G->hidden;
    size_t wzr = (size_t)(2 * G->hidden) * cat;
    size_t wnn = (size_t)G->hidden * cat;
    G->wzr = (int8_t *)audio_arena_alloc(arena, wzr);
    G->bzr = (int32_t *)audio_arena_alloc(arena, (size_t)(2 * G->hidden) * sizeof(int32_t));
    G->wn = (int8_t *)audio_arena_alloc(arena, wnn);
    G->bn = (int32_t *)audio_arena_alloc(arena, (size_t)G->hidden * sizeof(int32_t));
    if (!G->wzr || !G->bzr || !G->wn || !G->bn) return -1;
    if (rd(f, G->wzr, wzr) ||
        rd(f, G->bzr, (size_t)(2 * G->hidden) * sizeof(int32_t)) ||
        rd(f, G->wn, wnn) ||
        rd(f, G->bn, (size_t)G->hidden * sizeof(int32_t))) {
        return -1;
    }
    return 0;
}

int audio_ainr_init(AudioAinrModel *m, const char *path, int max_samples, AudioArena *arena) {
    if (audio_ainr_init_args_check(m, path, max_samples, arena) != 0) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open model: %s\n", path);
        return -1;
    }
    AudioAinrHead h;
    if (read_head(f, &h) != 0) {
        fprintf(stderr, "bad model header\n");
        fclose(f);
        return -1;
    }
    memset(m, 0, sizeof(*m));
    m->n_conv = h.n_conv;
    m->n_gru = h.n_gru;
    m->groups = h.groups;
    m->hidden = h.hidden;
    m->bands = h.bands;
    m->df_order = h.df_order;
    m->df_bins = h.df_bins;
    m->n_fft = h.n_fft;
    m->hop = h.hop;
    m->n_freq = h.n_freq;
    m->norm_mean = h.norm_mean;
    m->norm_std = h.norm_std;
    m->in_scale = h.in_scale;
    m->mask_scale = h.mask_scale;
    m->df_scale = h.df_scale;
    m->erb_eps = h.erb_eps;
    m->n_lut = h.n_lut;

    /* 分配顺序必须与 scan_measure 完全一致 */
    m->conv = (AudioAinrConv *)audio_arena_alloc(
        arena, (size_t)h.n_conv * sizeof(AudioAinrConv));
    m->gru = (AudioAinrGRU *)audio_arena_alloc(
        arena, (size_t)h.n_gru * sizeof(AudioAinrGRU));
    size_t nm = (size_t)h.bands * h.n_freq;
    m->erb_M = (float *)audio_arena_alloc(arena, nm * sizeof(float));
    m->erb_col = (float *)audio_arena_alloc(arena, (size_t)h.n_freq * sizeof(float));
    m->luts = (int8_t *)audio_arena_alloc(arena, (size_t)h.n_lut * 256);
    if (!m->conv || !m->gru || !m->erb_M || !m->erb_col || !m->luts) {
        fclose(f);
        return -1;
    }
    memset(m->conv, 0, (size_t)h.n_conv * sizeof(AudioAinrConv));
    memset(m->gru, 0, (size_t)h.n_gru * sizeof(AudioAinrGRU));

    if (rd(f, m->erb_M, nm * sizeof(float)) ||
        rd(f, m->erb_col, (size_t)h.n_freq * sizeof(float))) {
        fclose(f);
        return -1;
    }
    for (int i = 0; i < h.n_lut; ++i) {
        int32_t act;
        float sc[2];
        if (rd(f, &act, 4) || rd(f, sc, sizeof(sc)) ||
            rd(f, m->luts + (size_t)i * 256, 256)) {
            fclose(f);
            return -1;
        }
    }

    AudioDfnDims *d = &m->dims;
    memset(d, 0, sizeof(*d));
    d->bands = h.bands;
    d->n_freq = h.n_freq;
    d->groups = h.groups;
    d->hidden = h.hidden;
    d->n_layers = h.n_gru / h.groups;
    d->df_cout = 2 * h.df_order * h.df_bins;

    for (int i = 0; i < h.n_conv; ++i) {
        if (load_conv(f, &m->conv[i], arena, m->luts, (size_t)h.n_lut) != 0) {
            fclose(f);
            return -1;
        }
        int inH;
        if (i == 0) inH = h.bands;
        else if (i < 3) inH = d->enc_f[i - 1];
        else if (i == 3) inH = d->enc_f[2];
        else if (i < 6) inH = d->dec_f[i - 4];
        else inH = d->dec_f[2];
        int hin = m->conv[i].up ? inH * 2 : inH;
        int outH = out_dim(hin, m->conv[i].kh, m->conv[i].pad_h, m->conv[i].stride_h);
        if (outH <= 0) {
            fclose(f);
            return -1;
        }
        if (i < 3) { d->enc_ch[i] = m->conv[i].cout; d->enc_f[i] = outH; }
        else if (i < 6) { d->dec_ch[i - 3] = m->conv[i].cout; d->dec_f[i - 3] = outH; }
        else d->mask_f = outH;
    }
    int cpg = d->enc_ch[2] / h.groups;
    if (cpg <= 0 || d->enc_f[2] <= 0) {
        fclose(f);
        return -1;
    }
    d->cmax = cpg * d->enc_f[2];
    if (d->hidden > d->cmax) d->cmax = d->hidden;
    /* GRU 输出按 [groups*hidden] 存储，解码器首层按 [cpg][enc_f] 解释，二者必须一致。 */
    if (d->groups * d->hidden != cpg * d->enc_f[2] || m->conv[3].cin != cpg) {
        fclose(f);
        return -1;
    }

    for (int i = 0; i < h.n_gru; ++i) {
        if (load_gru(f, &m->gru[i], arena, m->luts, (size_t)h.n_lut) != 0) {
            fclose(f);
            return -1;
        }
        if (m->gru[i].cin != (i < h.groups ? cpg * d->enc_f[2] : h.hidden)) {
            fclose(f);
            return -1;
        }
        if (i == 0) m->s_g = m->gru[i].s_g;
    }

    {
        int32_t a[2];
        float b[3];
        if (rd(f, a, sizeof(a)) || rd(f, b, sizeof(b))) {
            fclose(f);
            return -1;
        }
        if (a[0] != d->df_cout || a[1] != h.groups * h.hidden) {
            fclose(f);
            return -1;
        }
        m->df.cout = a[0];
        m->df.cin = a[1];
        m->df.sw = b[0];
        m->df.s_in = b[1];
        m->df.s_out = b[2];
        if (m->df.s_out <= 0.0f) {
            fclose(f);
            return -1;
        }
        m->df.mult = m->df.sw * m->df.s_in / m->df.s_out;
        size_t nw = (size_t)a[0] * a[1];
        m->df.w = (int8_t *)audio_arena_alloc(arena, nw);
        m->df.bias = (int32_t *)audio_arena_alloc(arena, (size_t)a[0] * sizeof(int32_t));
        if (!m->df.w || !m->df.bias ||
            rd(f, m->df.w, nw) || rd(f, m->df.bias, (size_t)a[0] * sizeof(int32_t))) {
            fclose(f);
            return -1;
        }
    }

    m->max_frames = 0;
    fclose(f);
    return 0;
}

void audio_ainr_deinit(AudioAinrModel *m) {
    if (!m) return;
    memset(m, 0, sizeof(*m));
}

/* ---------------- 前向 ---------------- */

int audio_ainr_process(const AudioAinrModel *m, AudioCommon *common, float *scratch) {
    if (audio_ainr_process_args_check(m, common, scratch) != 0) return -1;
    const int F = m->n_freq, B = m->bands, G = m->groups, Hd = m->hidden;
    const int nl = m->dims.n_layers;
    const int cpg = m->dims.enc_ch[2] / G;
    const int encF = m->dims.enc_f[2];
    const int T = common->cur_frames;

    AudioDfnScratch s;
    scratch_layout(&m->dims, T, (uint8_t *)scratch, &s);

    /* 1) ERB 特征：|X| -> 32 频带 -> log/归一化 -> int8 */
    for (int t = 0; t < T; ++t) {
        const float *re = common->spec_re + (size_t)t * F;
        const float *im = common->spec_im + (size_t)t * F;
        for (int e = 0; e < B; ++e) {
            const float *Me = m->erb_M + (size_t)e * F;
            float acc = 0.0f;
            for (int f = 0; f < F; ++f) {
                float xr = re[f], xi = im[f];
                acc += Me[f] * sqrtf(xr * xr + xi * xi);
            }
            float feat = (logf(acc + m->erb_eps) - m->norm_mean) / m->norm_std;
            int q = clamp_q((int)lrintf(feat / m->in_scale));
            s.f0[(size_t)e * T + t] = (int8_t)q;
        }
    }

    /* 2) 编码器 */
    audio_ainr_conv2d_i8(s.f0, B, T, &m->conv[0], s.f1);
    audio_ainr_conv2d_i8(s.f1, m->dims.enc_f[0], T, &m->conv[1], s.f2);
    audio_ainr_conv2d_i8(s.f2, m->dims.enc_f[1], T, &m->conv[2], s.f3);

    /* 编码器输出 requant 到 GRU 共享 scale s_g */
    {
        size_t n3 = (size_t)m->dims.enc_ch[2] * encF * T;
        float rq = m->conv[2].s_out / m->s_g;
        for (size_t i = 0; i < n3; ++i) {
            s.f3[i] = (int8_t)clamp_q((int)lrintf((float)s.f3[i] * rq));
        }
    }

    /* 3) 分组 GRU */
    memset(s.hstate, 0, (size_t)nl * G * Hd);
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < G; ++g) {
            int8_t *xg = s.xin + (size_t)g * m->dims.cmax;
            for (int cl = 0; cl < cpg; ++cl) {
                int c = g * cpg + cl;
                for (int q = 0; q < encF; ++q) {
                    xg[cl * encF + q] = s.f3[((size_t)c * encF + q) * T + t];
                }
            }
        }
        for (int l = 0; l < nl; ++l) {
            for (int g = 0; g < G; ++g) {
                const int8_t *layer_in = (l == 0)
                    ? (s.xin + (size_t)g * m->dims.cmax)
                    : (s.hstate + ((size_t)(l - 1) * G + g) * Hd);
                int8_t *hh = s.hstate + ((size_t)l * G + g) * Hd;
                audio_ainr_gru_cell(layer_in, hh, &m->gru[l * G + g],
                                    s.zbuf, s.rbuf, s.rhbuf, s.nbuf, s.cat);
            }
        }
        for (int g = 0; g < G; ++g) {
            const int8_t *hh = s.hstate + ((size_t)(nl - 1) * G + g) * Hd;
            for (int j = 0; j < Hd; ++j) {
                s.dec0[(size_t)(g * Hd + j) * T + t] = hh[j];
            }
        }
    }

    /* 4) 解码器 */
    audio_ainr_conv2d_i8(s.dec0, encF, T, &m->conv[3], s.dec1);
    audio_ainr_conv2d_i8(s.dec1, m->dims.dec_f[0], T, &m->conv[4], s.dec2);
    audio_ainr_conv2d_i8(s.dec2, m->dims.dec_f[1], T, &m->conv[5], s.dec3);
    audio_ainr_conv2d_i8(s.dec3, m->dims.dec_f[2], T, &m->conv[6], s.mask);

    /* 5) mask_erb 上采样到线性频点 */
    for (int t = 0; t < T; ++t) {
        for (int f = 0; f < F; ++f) {
            float sum = 0.0f;
            for (int e = 0; e < B; ++e) {
                float mv = (float)s.mask[(size_t)e * T + t] * m->mask_scale;
                sum += m->erb_M[(size_t)e * F + f] * mv;
            }
            float col = m->erb_col[f];
            if (col < 1e-8f) col = 1e-8f;
            s.mask_lin[(size_t)f * T + t] = sum / col;
        }
    }

    /* 6) DF 系数头（逐帧线性） */
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < m->df.cin; ++k) s.dfx[k] = s.dec0[(size_t)k * T + t];
        audio_ainr_linear_i8(s.dfx, &m->df, s.dfy);
        for (int j = 0; j < m->df.cout; ++j) s.dfc[(size_t)j * T + t] = s.dfy[j];
    }

    /* 7) 深度滤波 / 高频实 mask */
    const int N = m->df_order, Bn = m->df_bins;
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < F; ++b) {
            float yr, yi;
            if (b < Bn) {
                float cr = 0.0f, ci = 0.0f;
                for (int i = 0; i < N; ++i) {
                    int ti = t - i;
                    if (ti < 0) continue;
                    size_t base = ((size_t)i * Bn + b) * 2;
                    float wr = (float)s.dfc[base * T + t] * m->df_scale;
                    float wi = (float)s.dfc[(base + 1) * T + t] * m->df_scale;
                    float xr = common->spec_re[(size_t)ti * F + b];
                    float xi = common->spec_im[(size_t)ti * F + b];
                    cr += wr * xr - wi * xi;
                    ci += wr * xi + wi * xr;
                }
                yr = cr;
                yi = ci;
            } else {
                float ml = s.mask_lin[(size_t)b * T + t];
                yr = ml * common->spec_re[(size_t)t * F + b];
                yi = ml * common->spec_im[(size_t)t * F + b];
            }
            common->out_re[(size_t)t * F + b] = yr;
            common->out_im[(size_t)t * F + b] = yi;
        }
        common->out_im[(size_t)t * F] = 0.0f;
        common->out_im[(size_t)t * F + (F - 1)] = 0.0f;
    }
    return 0;
}
