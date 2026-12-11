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

/* 一个块的前向临时区布局（指针全部指向调用方 scratch 内部）。 */
typedef struct {
    int8_t *f0, *f1, *f2, *f3; /* 编码器各层输出（宽度 EW = N + 2*halo） */
    int8_t *dec0, *dec1, *dec2, *dec3; /* 解码器各层（宽度 DW = N + halo） */
    int8_t *mask;      /* mask 头输出 [bands][DW] */
    float *mask_lin;   /* 当前帧线性频点 mask [n_freq] */
    int8_t *xin, *zbuf, *rbuf, *rhbuf, *nbuf, *cat;
    int8_t *dfx, *dfy; /* DF 系数头输入/输出（逐帧） */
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

static int audio_ainr_get_size_args_check(const char *path, const size_t *bytes) {
    if (!path || path[0] == '\0' || !bytes) return -1;
    return 0;
}

static int audio_ainr_init_args_check(const AudioAinrModel *m, const char *path,
                                      const AudioArena *arena) {
    if (!m || !path || path[0] == '\0' || !arena) return -1;
    return 0;
}

static int audio_ainr_scratch_args_check(const AudioAinrMeta *meta, int block_frames,
                                         const size_t *bytes) {
    if (!meta || !bytes) return -1;
    if (meta->bands <= 0 || meta->n_freq <= 0 || block_frames <= 0) return -1;
    if (block_frames < 2 * AUDIO_STREAM_HALO) return -1;
    return 0;
}

static int audio_ainr_step_args_check(const AudioAinrModel *m, const AudioCommon *c,
                                      const float *scratch) {
    if (!m || !c || !scratch) return -1;
    if (!c->spec_re || !c->spec_im || !c->out_re || !c->out_im) return -1;
    if (c->n_freq != m->n_freq) return -1;
    if (!m->conv || !m->gru || !m->erb_M || !m->erb_col || !m->luts || !m->df.w) return -1;
    if (!m->hstate || !m->ghist) return -1;
    return 0;
}

/* ---------------- scratch 布局 ---------------- */

/* 布局只由维度与 block_frames 决定，与音频长度无关。
 *   EW = N + 2*halo（编码器），DW = N + halo（解码器）。 */
static size_t scratch_layout(const AudioDfnDims *d, int block_frames,
                             uint8_t *base, AudioDfnScratch *s) {
    const int EW = block_frames + 2 * AUDIO_STREAM_HALO;
    const int DW = block_frames + AUDIO_STREAM_HALO;
    size_t used = 0;
#define ALLOC(field, bytes)                                                   \
    do {                                                                      \
        used = audio_mem_align_up(used, AUDIO_MEM_ALIGN);                     \
        if (base) s->field = (void *)(base + used);                           \
        used += (size_t)(bytes);                                              \
    } while (0)

    ALLOC(f0, (size_t)d->bands * EW);
    ALLOC(f1, (size_t)d->enc_ch[0] * d->enc_f[0] * EW);
    ALLOC(f2, (size_t)d->enc_ch[1] * d->enc_f[1] * EW);
    ALLOC(f3, (size_t)d->enc_ch[2] * d->enc_f[2] * EW);
    ALLOC(dec0, (size_t)d->groups * d->hidden * DW);
    ALLOC(dec1, (size_t)d->dec_ch[0] * d->dec_f[0] * DW);
    ALLOC(dec2, (size_t)d->dec_ch[1] * d->dec_f[1] * DW);
    ALLOC(dec3, (size_t)d->dec_ch[2] * d->dec_f[2] * DW);
    ALLOC(mask, (size_t)d->mask_f * DW);
    ALLOC(mask_lin, (size_t)d->n_freq * sizeof(float));
    ALLOC(xin, (size_t)d->groups * d->cmax);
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

/* 扫描参数包：测量常驻内存并推导层维度。不写任何内存。 */
static int scan_measure(FILE *f, const AudioAinrHead *h, size_t *out_used,
                        AudioDfnDims *dims) {
    size_t used = 0;
    const int n_layers = h->n_gru / h->groups;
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
    dims->n_layers = n_layers;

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

    /* GRU 流式状态 */
    used = add_alloc(used, (size_t)n_layers * dims->groups * dims->hidden);
    used = add_alloc(used, (size_t)AUDIO_STREAM_HIST * dims->groups * dims->hidden);

    (void)maxch;
    *out_used = audio_mem_align_up(used, AUDIO_MEM_ALIGN);
    return 0;
}

int audio_ainr_get_size(const char *path, AudioAinrMeta *meta, size_t *bytes) {
    if (audio_ainr_get_size_args_check(path, bytes) != 0) return -1;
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
    AudioDfnDims dims;
    memset(&dims, 0, sizeof(dims));
    size_t used = 0;
    if (scan_measure(f, &h, &used, &dims) != 0) {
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
        meta->channels = maxch;
        meta->bytes = used;
        meta->dims = dims;
    }
    *bytes = used;
    return 0;
}

int audio_ainr_get_scratch_size(const AudioAinrMeta *meta, int block_frames, size_t *bytes) {
    if (audio_ainr_scratch_args_check(meta, block_frames, bytes) != 0) return -1;
    AudioDfnScratch dummy;
    *bytes = scratch_layout(&meta->dims, block_frames, NULL, &dummy);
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

int audio_ainr_init(AudioAinrModel *m, const char *path, AudioArena *arena) {
    if (audio_ainr_init_args_check(m, path, arena) != 0) return -1;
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

    /* 流式状态：GRU 隐状态与 g 历史环 */
    m->hstate = (int8_t *)audio_arena_alloc(
        arena, (size_t)d->n_layers * d->groups * d->hidden);
    m->ghist = (int8_t *)audio_arena_alloc(
        arena, (size_t)AUDIO_STREAM_HIST * d->groups * d->hidden);
    if (!m->hstate || !m->ghist) {
        fclose(f);
        return -1;
    }

    fclose(f);
    audio_ainr_reset(m);
    return 0;
}

void audio_ainr_reset(AudioAinrModel *m) {
    if (!m) return;
    m->gru_next = 0;
    if (m->hstate) {
        memset(m->hstate, 0, (size_t)m->dims.n_layers * m->groups * m->hidden);
    }
    if (m->ghist) {
        memset(m->ghist, 0, (size_t)AUDIO_STREAM_HIST * m->groups * m->hidden);
    }
}

void audio_ainr_deinit(AudioAinrModel *m) {
    if (!m) return;
    memset(m, 0, sizeof(*m));
}

/* ---------------- 流式前向（单块） ---------------- */

/* 把越界帧（绝对帧号 <0 或 >=T）对应的列清零。
 * 每层卷积的零填充只作用于该层输入，所以 halo 区必须在每层之后重新清零；
 * 否则上一层在 halo 区算出的非零值会污染边界帧，与离线/训练参考不一致。
 * 参数：buf 通道优先 [chan][width]；frame0 为第 0 列对应的绝对帧号。 */
static void zero_oob_cols(int8_t *buf, int chan, int width, long long frame0, long long T) {
    if (frame0 >= 0 && frame0 + width <= T) return;
    for (int j = 0; j < width; ++j) {
        const long long fr = frame0 + j;
        if (fr >= 0 && fr < T) continue;
        for (int c = 0; c < chan; ++c) buf[(size_t)c * width + j] = 0;
    }
}

int audio_ainr_step(AudioAinrModel *m, AudioCommon *c, float *scratch, long long s) {
    if (audio_ainr_step_args_check(m, c, scratch) != 0) return -1;
    const int F = m->n_freq, B = m->bands, G = m->groups, Hd = m->hidden;
    const int nl = m->dims.n_layers;
    const int cpg = m->dims.enc_ch[2] / G;
    const int encF = m->dims.enc_f[2];
    const int N = c->block_frames;
    const int EW = c->enc_width, DW = c->dec_width;
    const int GH = G * Hd;
    const long long T = c->frames_produced;
    if (s < 0) return -1;
    const int n_out = (T - s) < (long long)N ? (int)(T - s) : N;
    if (n_out <= 0) return 0;

    AudioDfnScratch sc;
    scratch_layout(&m->dims, N, (uint8_t *)scratch, &sc);

    /* 1) ERB 特征：帧 s-6 .. s+N+5，越界帧置 0（等价卷积零填充） */
    for (int j = 0; j < EW; ++j) {
        const long long fr = s - AUDIO_STREAM_HALO + j;
        if (fr < 0 || fr >= T) {
            for (int e = 0; e < B; ++e) sc.f0[(size_t)e * EW + j] = 0;
            continue;
        }
        const int slot = (int)(fr % EW);
        const float *re = c->spec_re + (size_t)slot * F;
        const float *im = c->spec_im + (size_t)slot * F;
        for (int e = 0; e < B; ++e) {
            const float *Me = m->erb_M + (size_t)e * F;
            float acc = 0.0f;
            for (int f = 0; f < F; ++f) {
                const float xr = re[f], xi = im[f];
                acc += Me[f] * sqrtf(xr * xr + xi * xi);
            }
            const float feat = (logf(acc + m->erb_eps) - m->norm_mean) / m->norm_std;
            sc.f0[(size_t)e * EW + j] = (int8_t)clamp_q((int)lrintf(feat / m->in_scale));
        }
    }

    /* 2) 编码器：在 EW 帧上计算，取中间有效段。每层后清零越界列，等价逐层零填充。 */
    audio_ainr_conv2d_i8(sc.f0, B, EW, &m->conv[0], sc.f1);
    zero_oob_cols(sc.f1, m->dims.enc_ch[0] * m->dims.enc_f[0], EW, s - AUDIO_STREAM_HALO, T);
    audio_ainr_conv2d_i8(sc.f1, m->dims.enc_f[0], EW, &m->conv[1], sc.f2);
    zero_oob_cols(sc.f2, m->dims.enc_ch[1] * m->dims.enc_f[1], EW, s - AUDIO_STREAM_HALO, T);
    audio_ainr_conv2d_i8(sc.f2, m->dims.enc_f[1], EW, &m->conv[2], sc.f3);

    /* 编码器输出 requant 到 GRU 共享 scale s_g */
    {
        const size_t n3 = (size_t)m->dims.enc_ch[2] * encF * EW;
        const float rq = m->conv[2].s_out / m->s_g;
        for (size_t i = 0; i < n3; ++i) {
            sc.f3[i] = (int8_t)clamp_q((int)lrintf((float)sc.f3[i] * rq));
        }
    }

    /* 3) 组解码输入缓冲：先填历史段 [s-3, gru_next)。dec0 为通道优先 [GH][DW]。 */
    memset(sc.dec0, 0, (size_t)GH * DW);
    for (long long fr = s - 3; fr < m->gru_next; ++fr) {
        const int i = (int)(fr - (s - 3));
        if (i < 0 || i >= DW) continue;
        if (fr < 0 || fr >= T) continue;
        const int8_t *src = m->ghist + (size_t)(fr % AUDIO_STREAM_HIST) * GH;
        for (int ch = 0; ch < GH; ++ch) sc.dec0[(size_t)ch * DW + i] = src[ch];
    }

    /* 4) 逐帧 GRU：处理 [gru_next, s+N+2]，每帧只算一次 */
    for (long long fr = m->gru_next; fr <= s + N + 2 && fr < T; ++fr) {
        const int j = (int)(fr - (s - AUDIO_STREAM_HALO));
        for (int g = 0; g < G; ++g) {
            int8_t *xg = sc.xin + (size_t)g * m->dims.cmax;
            for (int cl = 0; cl < cpg; ++cl) {
                const int ch = g * cpg + cl;
                for (int q = 0; q < encF; ++q) {
                    xg[cl * encF + q] = sc.f3[((size_t)ch * encF + q) * EW + j];
                }
            }
        }
        for (int l = 0; l < nl; ++l) {
            for (int g = 0; g < G; ++g) {
                const int8_t *lin = (l == 0)
                    ? (sc.xin + (size_t)g * m->dims.cmax)
                    : (m->hstate + ((size_t)(l - 1) * G + g) * Hd);
                int8_t *hh = m->hstate + ((size_t)l * G + g) * Hd;
                audio_ainr_gru_cell(lin, hh, &m->gru[l * G + g],
                                    sc.zbuf, sc.rbuf, sc.rhbuf, sc.nbuf, sc.cat);
            }
        }
        const int i = (int)(fr - (s - 3));
        for (int g = 0; g < G; ++g) {
            const int8_t *hh = m->hstate + ((size_t)(nl - 1) * G + g) * Hd;
            if (i >= 0 && i < DW) {
                for (int j = 0; j < Hd; ++j) {
                    sc.dec0[(size_t)(g * Hd + j) * DW + i] = hh[j];
                }
            }
            memcpy(m->ghist + (size_t)(fr % AUDIO_STREAM_HIST) * GH + (size_t)g * Hd,
                   hh, (size_t)Hd);
        }
    }
    m->gru_next = s + N + 3;

    /* 5) 解码器。dec0 越界帧已置 0，中间两层同样清零越界列。 */
    audio_ainr_conv2d_i8(sc.dec0, encF, DW, &m->conv[3], sc.dec1);
    zero_oob_cols(sc.dec1, m->dims.dec_ch[0] * m->dims.dec_f[0], DW, s - 3, T);
    audio_ainr_conv2d_i8(sc.dec1, m->dims.dec_f[0], DW, &m->conv[4], sc.dec2);
    zero_oob_cols(sc.dec2, m->dims.dec_ch[1] * m->dims.dec_f[1], DW, s - 3, T);
    audio_ainr_conv2d_i8(sc.dec2, m->dims.dec_f[1], DW, &m->conv[5], sc.dec3);
    audio_ainr_conv2d_i8(sc.dec3, m->dims.dec_f[2], DW, &m->conv[6], sc.mask);

    /* 6) 逐输出帧：ERB mask 上采样 -> DF 系数 -> 深度滤波 / 高频实 mask */
    const int NDF = m->df_order, Bn = m->df_bins;
    for (int k = 0; k < n_out; ++k) {
        const long long t = s + k;
        const int i = k + 3; /* 解码器缓冲索引：帧 t 对应 s-3+i */

        for (int f = 0; f < F; ++f) {
            float sum = 0.0f;
            for (int e = 0; e < B; ++e) {
                const float mv = (float)sc.mask[(size_t)e * DW + i] * m->mask_scale;
                sum += m->erb_M[(size_t)e * F + f] * mv;
            }
            float col = m->erb_col[f];
            if (col < 1e-8f) col = 1e-8f;
            sc.mask_lin[f] = sum / col;
        }

        for (int kk = 0; kk < m->df.cin; ++kk) sc.dfx[kk] = sc.dec0[(size_t)kk * DW + i];
        audio_ainr_linear_i8(sc.dfx, &m->df, sc.dfy);

        float *ore = c->out_re + (size_t)k * F;
        float *oim = c->out_im + (size_t)k * F;
        const int slot_t = (int)(t % EW);
        for (int b = 0; b < F; ++b) {
            float yr, yi;
            if (b < Bn) {
                float cr = 0.0f, ci = 0.0f;
                for (int q = 0; q < NDF; ++q) {
                    const long long ti = t - q;
                    if (ti < 0) continue;
                    const size_t base = ((size_t)q * Bn + b) * 2;
                    const float wr = (float)sc.dfy[base] * m->df_scale;
                    const float wi = (float)sc.dfy[base + 1] * m->df_scale;
                    const int sl = (int)(ti % EW);
                    const float xr = c->spec_re[(size_t)sl * F + b];
                    const float xi = c->spec_im[(size_t)sl * F + b];
                    cr += wr * xr - wi * xi;
                    ci += wr * xi + wi * xr;
                }
                yr = cr;
                yi = ci;
            } else {
                const float ml = sc.mask_lin[b];
                yr = ml * c->spec_re[(size_t)slot_t * F + b];
                yi = ml * c->spec_im[(size_t)slot_t * F + b];
            }
            ore[b] = yr;
            oim[b] = yi;
        }
        oim[0] = 0.0f;
        oim[F - 1] = 0.0f;
    }
    return 0;
}
