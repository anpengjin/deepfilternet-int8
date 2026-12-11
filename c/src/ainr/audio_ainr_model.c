#include "audio_ainr_model.h"
#include "audio_error.h"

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

/* 从文件读取固定字节数，成功返回 AUDIO_OK；读取不足返回 AUDIO_AINR_ERROR_IO。 */
static int rd(FILE *f, void *buf, size_t bytes) {
    return fread(buf, 1, bytes, f) == bytes ? AUDIO_OK : AUDIO_AINR_ERROR_IO;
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
    if (!path || path[0] == '\0' || !bytes) return AUDIO_AINR_ERROR_PARAM;
    return AUDIO_OK;
}

static int audio_ainr_init_args_check(const AudioAinrModel *model_module, const char *path,
                                      const AudioArena *arena) {
    if (!model_module || !path || path[0] == '\0' || !arena) return AUDIO_AINR_ERROR_PARAM;
    return AUDIO_OK;
}

static int audio_ainr_scratch_args_check(const AudioAinrMeta *meta, int block_frames,
                                         const size_t *bytes) {
    if (!meta || !bytes) return AUDIO_AINR_ERROR_PARAM;
    if (meta->bands <= 0 || meta->n_freq <= 0 || block_frames <= 0) return AUDIO_AINR_ERROR_PARAM;
    if (block_frames < 2 * AUDIO_STREAM_HALO) return AUDIO_AINR_ERROR_PARAM;
    return AUDIO_OK;
}

static int audio_ainr_apply_args_check(const AudioAinrModel *model_module,
                                       const AudioCommon *common_module,
                                       const float *scratch) {
    if (!model_module || !common_module || !scratch) return AUDIO_AINR_ERROR_PARAM;
    if (!common_module->spec_re || !common_module->spec_im) return AUDIO_AINR_ERROR_PARAM;
    if (!common_module->out_re || !common_module->out_im) return AUDIO_AINR_ERROR_PARAM;
    if (common_module->n_freq != model_module->n_freq) return AUDIO_AINR_ERROR_PARAM;
    if (!model_module->conv || !model_module->gru || !model_module->erb_M) {
        return AUDIO_AINR_ERROR_PARAM;
    }
    if (!model_module->erb_col || !model_module->luts || !model_module->df.w) {
        return AUDIO_AINR_ERROR_PARAM;
    }
    if (!model_module->hstate || !model_module->ghist) return AUDIO_AINR_ERROR_PARAM;
    return AUDIO_OK;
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
    if (rd(f, &magic, 4) || rd(f, &ver, 4)) return AUDIO_AINR_ERROR_IO;
    if (magic != AUDIO_AINR_MAGIC || ver != AUDIO_AINR_VERSION) return AUDIO_AINR_ERROR_FORMAT;
    if (rd(f, hdr, sizeof(hdr)) || rd(f, fs, sizeof(fs))) return AUDIO_AINR_ERROR_IO;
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

    if (h->n_conv < 1 || h->n_gru < 1 || h->groups < 1 || h->hidden < 1) {
        return AUDIO_AINR_ERROR_FORMAT;
    }
    if (h->bands < 1 || h->df_order < 1 || h->df_bins < 1 || h->n_lut < 1) {
        return AUDIO_AINR_ERROR_FORMAT;
    }
    if (h->n_fft <= 0 || h->hop <= 0 || h->n_freq != h->n_fft / 2 + 1) {
        return AUDIO_AINR_ERROR_FORMAT;
    }
    if (h->n_gru % h->groups != 0) return AUDIO_AINR_ERROR_FORMAT;
    if (h->df_bins > h->n_freq) return AUDIO_AINR_ERROR_FORMAT;
    if (h->norm_std <= 0.0f || h->in_scale <= 0.0f || h->mask_scale <= 0.0f ||
        h->df_scale <= 0.0f || h->erb_eps <= 0.0f) {
        return AUDIO_AINR_ERROR_FORMAT;
    }
    return AUDIO_OK;
}

typedef struct {
    int cout, cin, kh, kw, pad_h, pad_w, sh, sw, up, act_lut;
    float sw_w, s_in, s_q, s_out;
} ConvMeta;

/* 读取单个卷积的元数据。
 * 返回：AUDIO_OK 成功；读取失败返回 AUDIO_AINR_ERROR_IO；字段非法返回 AUDIO_AINR_ERROR_FORMAT。 */
static int read_conv_meta(FILE *f, ConvMeta *meta) {
    int32_t a[10];
    float b[4];
    if (rd(f, a, sizeof(a)) || rd(f, b, sizeof(b))) return AUDIO_AINR_ERROR_IO;
    meta->cout = a[0]; meta->cin = a[1]; meta->kh = a[2]; meta->kw = a[3];
    meta->pad_h = a[4]; meta->pad_w = a[5]; meta->sh = a[6]; meta->sw = a[7];
    meta->up = a[8]; meta->act_lut = a[9];
    meta->sw_w = b[0]; meta->s_in = b[1]; meta->s_q = b[2]; meta->s_out = b[3];
    if (meta->cout <= 0 || meta->cin <= 0 || meta->kh <= 0 || meta->kw <= 0) {
        return AUDIO_AINR_ERROR_FORMAT;
    }
    if (meta->sh <= 0 || meta->sw <= 0 || meta->sw_w <= 0.0f || meta->s_in <= 0.0f ||
        meta->s_q <= 0.0f || meta->s_out <= 0.0f) {
        return AUDIO_AINR_ERROR_FORMAT;
    }
    if (meta->act_lut < 0) return AUDIO_AINR_ERROR_FORMAT;
    return AUDIO_OK;
}

/* 参数区（conv/gru 结构数组 + ERB 矩阵 + 列和 + LUT）字节数。
 * 参数：head 参数包头部。
 * 返回：对齐后的字节数。 */
static size_t measure_param_bytes(const AudioAinrHead *head) {
    size_t used = 0;
    used = add_alloc(used, (size_t)head->n_conv * sizeof(AudioAinrConv));
    used = add_alloc(used, (size_t)head->n_gru * sizeof(AudioAinrGRU));
    used = add_alloc(used, (size_t)head->bands * head->n_freq * sizeof(float));
    used = add_alloc(used, (size_t)head->n_freq * sizeof(float));
    used = add_alloc(used, (size_t)head->n_lut * 256);
    return used;
}

/* 跳过 ERB 矩阵、列和与全部 LUT。
 * 参数：f 已定位到 ERB 区；head 参数包头部。
 * 返回：AUDIO_OK 成功；读取/定位失败返回 AUDIO_AINR_ERROR_IO。 */
static int skip_erb_and_luts(FILE *f, const AudioAinrHead *head) {
    if (fseek(f, (long)((size_t)head->bands * head->n_freq * sizeof(float) +
                        (size_t)head->n_freq * sizeof(float)), SEEK_CUR) != 0) {
        return AUDIO_AINR_ERROR_IO;
    }
    for (int i = 0; i < head->n_lut; ++i) {
        int32_t act;
        float sc[2];
        if (rd(f, &act, 4) || rd(f, sc, sizeof(sc))) return AUDIO_AINR_ERROR_IO;
        if (fseek(f, 256, SEEK_CUR) != 0) return AUDIO_AINR_ERROR_IO;
    }
    return AUDIO_OK;
}

/* 扫描 7 层卷积：推导各层输出维度并累加权重/偏置字节数。
 * 参数：f 已定位到卷积区；head 头部；used 字节数累加；dims 输出维度。
 * 返回：AUDIO_OK 成功；格式非法返回 AUDIO_AINR_ERROR_FORMAT；读取失败返回 AUDIO_AINR_ERROR_IO。 */
static int scan_conv_layers(FILE *f, const AudioAinrHead *head, size_t *used,
                            AudioDfnDims *dims) {
    for (int i = 0; i < head->n_conv; ++i) {
        ConvMeta meta;
        int ret = read_conv_meta(f, &meta);
        if (ret != AUDIO_OK) {
            return ret;
        }
        int in_height;
        if (i == 0) in_height = head->bands;
        else if (i < 3) in_height = dims->enc_f[i - 1];
        else if (i == 3) in_height = dims->enc_f[2];
        else if (i < 6) in_height = dims->dec_f[i - 4];
        else in_height = dims->dec_f[2];
        const int up_height = meta.up ? in_height * 2 : in_height;
        const int out_height = out_dim(up_height, meta.kh, meta.pad_h, meta.sh);
        if (out_height <= 0 || in_height <= 0) return AUDIO_AINR_ERROR_FORMAT;
        if (i < 3) {
            dims->enc_ch[i] = meta.cout;
            dims->enc_f[i] = out_height;
        } else if (i < 6) {
            dims->dec_ch[i - 3] = meta.cout;
            dims->dec_f[i - 3] = out_height;
        } else {
            dims->mask_f = out_height;
        }
        const size_t weight_bytes = (size_t)meta.cout * meta.cin * meta.kh * meta.kw;
        const size_t bias_bytes = (size_t)meta.cout * sizeof(int32_t);
        *used = add_alloc(*used, weight_bytes);
        *used = add_alloc(*used, bias_bytes);
        if (fseek(f, (long)(weight_bytes + bias_bytes), SEEK_CUR) != 0) {
            return AUDIO_AINR_ERROR_IO;
        }
    }
    return AUDIO_OK;
}

/* 扫描 GRU 层：校验 hidden 并累加权重/偏置字节数。
 * 参数：f 已定位到 GRU 区；head 头部；used 字节数累加。
 * 返回：AUDIO_OK 成功；格式非法返回 AUDIO_AINR_ERROR_FORMAT；读取失败返回 AUDIO_AINR_ERROR_IO。 */
static int scan_gru_layers(FILE *f, const AudioAinrHead *head, size_t *used) {
    for (int i = 0; i < head->n_gru; ++i) {
        int32_t meta[4];
        float params[7];
        if (rd(f, meta, sizeof(meta)) || rd(f, params, sizeof(params))) {
            return AUDIO_AINR_ERROR_IO;
        }
        const int cin = meta[0], hidden = meta[1];
        if (cin <= 0 || hidden != head->hidden) return AUDIO_AINR_ERROR_FORMAT;
        const size_t cat = (size_t)cin + hidden;
        const size_t wzr = (size_t)(2 * hidden) * cat;
        const size_t wnn = (size_t)hidden * cat;
        *used = add_alloc(*used, wzr);
        *used = add_alloc(*used, (size_t)(2 * hidden) * sizeof(int32_t));
        *used = add_alloc(*used, wnn);
        *used = add_alloc(*used, (size_t)hidden * sizeof(int32_t));
        if (fseek(f, (long)(wzr + (size_t)(2 * hidden) * 4 + wnn +
                            (size_t)hidden * 4), SEEK_CUR) != 0) {
            return AUDIO_AINR_ERROR_IO;
        }
    }
    return AUDIO_OK;
}

/* 扫描 DF 系数头。
 * 参数：f 已定位到 DF 区；head 头部；used 字节数累加；dims 维度。
 * 返回：AUDIO_OK 成功；格式非法返回 AUDIO_AINR_ERROR_FORMAT；读取失败返回 AUDIO_AINR_ERROR_IO。 */
static int scan_df_head(FILE *f, const AudioAinrHead *head, size_t *used,
                        const AudioDfnDims *dims) {
    int32_t meta[2];
    float params[3];
    if (rd(f, meta, sizeof(meta)) || rd(f, params, sizeof(params))) {
        return AUDIO_AINR_ERROR_IO;
    }
    if (meta[0] != dims->df_cout || meta[1] != head->groups * head->hidden) {
        return AUDIO_AINR_ERROR_FORMAT;
    }
    const size_t weight_bytes = (size_t)meta[0] * meta[1];
    *used = add_alloc(*used, weight_bytes);
    *used = add_alloc(*used, (size_t)meta[0] * sizeof(int32_t));
    return AUDIO_OK;
}

/* 扫描参数包：测量常驻内存并推导层维度。不写任何内存。 */
static int scan_measure(FILE *f, const AudioAinrHead *head, size_t *out_used,
                        AudioDfnDims *dims) {
    size_t used = measure_param_bytes(head);
    const int n_layers = head->n_gru / head->groups;
    int ret = skip_erb_and_luts(f, head);
    if (ret != AUDIO_OK) {
        return ret;
    }

    dims->bands = head->bands;
    dims->n_freq = head->n_freq;
    dims->groups = head->groups;
    dims->hidden = head->hidden;
    dims->n_layers = n_layers;

    ret = scan_conv_layers(f, head, &used, dims);
    if (ret != AUDIO_OK) {
        return ret;
    }
    if (head->n_conv < 7) return AUDIO_AINR_ERROR_FORMAT;
    dims->df_cout = 2 * head->df_order * head->df_bins;
    const int cpg = dims->enc_ch[2] / head->groups;
    if (cpg <= 0 || dims->enc_f[2] <= 0) return AUDIO_AINR_ERROR_FORMAT;
    dims->cmax = cpg * dims->enc_f[2];
    if (dims->hidden > dims->cmax) dims->cmax = dims->hidden;
    if (dims->groups * dims->hidden != cpg * dims->enc_f[2]) return AUDIO_AINR_ERROR_FORMAT;
    if (dims->mask_f != head->bands) return AUDIO_AINR_ERROR_FORMAT;

    ret = scan_gru_layers(f, head, &used);
    if (ret != AUDIO_OK) {
        return ret;
    }
    ret = scan_df_head(f, head, &used, dims);
    if (ret != AUDIO_OK) {
        return ret;
    }

    /* GRU 流式状态 */
    used = add_alloc(used, (size_t)n_layers * dims->groups * dims->hidden);
    used = add_alloc(used, (size_t)AUDIO_STREAM_HIST * dims->groups * dims->hidden);
    *out_used = audio_mem_align_up(used, AUDIO_MEM_ALIGN);
    return AUDIO_OK;
}

int audio_ainr_get_size(const char *path, AudioAinrMeta *meta, size_t *bytes) {
    int ret = audio_ainr_get_size_args_check(path, bytes);
    if (ret != AUDIO_OK) {
        return ret;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open model: %s\n", path);
        return AUDIO_AINR_ERROR_IO;
    }
    AudioAinrHead h;
    ret = read_head(f, &h);
    if (ret != AUDIO_OK) {
        fprintf(stderr, "bad model header\n");
        fclose(f);
        return ret;
    }
    AudioDfnDims dims;
    memset(&dims, 0, sizeof(dims));
    size_t used = 0;
    ret = scan_measure(f, &h, &used, &dims);
    if (ret != AUDIO_OK) {
        fprintf(stderr, "truncated model file\n");
        fclose(f);
        return ret;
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
    return AUDIO_OK;
}

int audio_ainr_get_scratch_size(const AudioAinrMeta *meta, int block_frames, size_t *bytes) {
    int ret = audio_ainr_scratch_args_check(meta, block_frames, bytes);
    if (ret != AUDIO_OK) {
        return ret;
    }
    AudioDfnScratch dummy;
    *bytes = scratch_layout(&meta->dims, block_frames, NULL, &dummy);
    return AUDIO_OK;
}

/* ---------------- 加载 ---------------- */

/* 读取并分配单层卷积权重。
 * 返回：AUDIO_OK 成功；格式非法返回 AUDIO_AINR_ERROR_FORMAT；读取失败返回 AUDIO_AINR_ERROR_IO；
 *       内存不足返回 AUDIO_AINR_ERROR_MEM。 */
static int load_conv(FILE *f, AudioAinrConv *L, AudioArena *arena, const int8_t *luts,
                     size_t lut_count) {
    ConvMeta meta;
    int ret = read_conv_meta(f, &meta);
    if (ret != AUDIO_OK) {
        return ret;
    }
    if (meta.act_lut < 0 || (size_t)meta.act_lut >= lut_count) return AUDIO_AINR_ERROR_FORMAT;
    L->cout = meta.cout; L->cin = meta.cin; L->kh = meta.kh; L->kw = meta.kw;
    L->pad_h = meta.pad_h; L->pad_w = meta.pad_w;
    L->stride_h = meta.sh; L->stride_w = meta.sw;
    L->up = meta.up; L->act_lut = meta.act_lut;
    L->sw = meta.sw_w; L->s_in = meta.s_in; L->s_q = meta.s_q; L->s_out = meta.s_out;
    L->mult = meta.sw_w * meta.s_in / meta.s_q;
    L->lut = luts + (size_t)meta.act_lut * 256;

    size_t nw = (size_t)meta.cout * meta.cin * meta.kh * meta.kw;
    L->w = (int8_t *)audio_arena_alloc(arena, nw);
    L->bias = (int32_t *)audio_arena_alloc(arena, (size_t)meta.cout * sizeof(int32_t));
    if (!L->w || !L->bias) return AUDIO_AINR_ERROR_MEM;
    if (rd(f, L->w, nw) || rd(f, L->bias, (size_t)meta.cout * sizeof(int32_t))) {
        return AUDIO_AINR_ERROR_IO;
    }
    return AUDIO_OK;
}

/* 读取并分配单层 GRU 权重。
 * 返回：AUDIO_OK 成功；格式非法返回 AUDIO_AINR_ERROR_FORMAT；读取失败返回 AUDIO_AINR_ERROR_IO；
 *       内存不足返回 AUDIO_AINR_ERROR_MEM。 */
static int load_gru(FILE *f, AudioAinrGRU *G, AudioArena *arena, const int8_t *luts,
                    size_t lut_count) {
    int32_t a[4];
    float b[7];
    if (rd(f, a, sizeof(a)) || rd(f, b, sizeof(b))) return AUDIO_AINR_ERROR_IO;
    G->cin = a[0];
    G->hidden = a[1];
    int lut_sig = a[2], lut_tanh = a[3];
    if (G->cin <= 0 || G->hidden <= 0) return AUDIO_AINR_ERROR_FORMAT;
    if (lut_sig < 0 || (size_t)lut_sig >= lut_count ||
        lut_tanh < 0 || (size_t)lut_tanh >= lut_count) {
        return AUDIO_AINR_ERROR_FORMAT;
    }
    G->sw_zr = b[0]; G->sw_n = b[1]; G->s_g = b[2]; G->s_zr = b[3];
    G->s_gate = b[4]; G->s_npre = b[5]; G->s_n = b[6];
    if (G->s_zr <= 0.0f || G->s_npre <= 0.0f || G->s_g <= 0.0f) return AUDIO_AINR_ERROR_FORMAT;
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
    if (!G->wzr || !G->bzr || !G->wn || !G->bn) return AUDIO_AINR_ERROR_MEM;
    if (rd(f, G->wzr, wzr) ||
        rd(f, G->bzr, (size_t)(2 * G->hidden) * sizeof(int32_t)) ||
        rd(f, G->wn, wnn) ||
        rd(f, G->bn, (size_t)G->hidden * sizeof(int32_t))) {
        return AUDIO_AINR_ERROR_IO;
    }
    return AUDIO_OK;
}

/* 把参数包头部字段复制到模型。
 * 参数：model_module 目标模型；head 参数包头部。
 * 返回：无。 */
static void ainr_apply_head(AudioAinrModel *model, const AudioAinrHead *head) {
    model->n_conv = head->n_conv;
    model->n_gru = head->n_gru;
    model->groups = head->groups;
    model->hidden = head->hidden;
    model->bands = head->bands;
    model->df_order = head->df_order;
    model->df_bins = head->df_bins;
    model->n_fft = head->n_fft;
    model->hop = head->hop;
    model->n_freq = head->n_freq;
    model->norm_mean = head->norm_mean;
    model->norm_std = head->norm_std;
    model->in_scale = head->in_scale;
    model->mask_scale = head->mask_scale;
    model->df_scale = head->df_scale;
    model->erb_eps = head->erb_eps;
    model->n_lut = head->n_lut;
}

/* 分配参数容器（conv/gru 结构数组、ERB 矩阵、列和、LUT）。
 * 参数：model_module 目标模型；head 头部；arena 内存池。
 * 返回：AUDIO_OK 成功；内存不足返回 AUDIO_AINR_ERROR_MEM。 */
static int ainr_alloc_tables(AudioAinrModel *model, const AudioAinrHead *head,
                             AudioArena *arena) {
    model->conv = (AudioAinrConv *)audio_arena_alloc(
        arena, (size_t)head->n_conv * sizeof(AudioAinrConv));
    model->gru = (AudioAinrGRU *)audio_arena_alloc(
        arena, (size_t)head->n_gru * sizeof(AudioAinrGRU));
    model->erb_M = (float *)audio_arena_alloc(
        arena, (size_t)head->bands * head->n_freq * sizeof(float));
    model->erb_col = (float *)audio_arena_alloc(arena, (size_t)head->n_freq * sizeof(float));
    model->luts = (int8_t *)audio_arena_alloc(arena, (size_t)head->n_lut * 256);
    if (!model->conv || !model->gru || !model->erb_M || !model->erb_col || !model->luts) {
        return AUDIO_AINR_ERROR_MEM;
    }
    memset(model->conv, 0, (size_t)head->n_conv * sizeof(AudioAinrConv));
    memset(model->gru, 0, (size_t)head->n_gru * sizeof(AudioAinrGRU));
    return AUDIO_OK;
}

/* 读取 ERB 矩阵、列和与全部 LUT。
 * 参数：f 参数包文件；model_module 目标模型；head 头部。
 * 返回：AUDIO_OK 成功；读取失败返回 AUDIO_AINR_ERROR_IO。 */
static int ainr_read_tables(FILE *f, AudioAinrModel *model, const AudioAinrHead *head) {
    const size_t nm = (size_t)head->bands * head->n_freq;
    if (rd(f, model->erb_M, nm * sizeof(float)) ||
        rd(f, model->erb_col, (size_t)head->n_freq * sizeof(float))) {
        return AUDIO_AINR_ERROR_IO;
    }
    for (int i = 0; i < head->n_lut; ++i) {
        int32_t act;
        float sc[2];
        if (rd(f, &act, 4) || rd(f, sc, sizeof(sc)) ||
            rd(f, model->luts + (size_t)i * 256, 256)) {
            return AUDIO_AINR_ERROR_IO;
        }
    }
    return AUDIO_OK;
}

/* 初始化维度表的基础字段。
 * 参数：model_module 目标模型；head 头部。
 * 返回：无。 */
static void ainr_set_dims(AudioAinrModel *model, const AudioAinrHead *head) {
    AudioDfnDims *dims = &model->dims;
    memset(dims, 0, sizeof(*dims));
    dims->bands = head->bands;
    dims->n_freq = head->n_freq;
    dims->groups = head->groups;
    dims->hidden = head->hidden;
    dims->n_layers = head->n_gru / head->groups;
    dims->df_cout = 2 * head->df_order * head->df_bins;
}

/* 读取 7 层卷积权重，并按实际层形状推导维度。
 * 参数：f 参数包文件；model_module 目标模型；head 头部；arena 内存池。
 * 返回：AUDIO_OK 成功；格式非法返回 AUDIO_AINR_ERROR_FORMAT；读取失败返回 AUDIO_AINR_ERROR_IO；
 *       内存不足返回 AUDIO_AINR_ERROR_MEM。 */
static int ainr_load_convs(FILE *f, AudioAinrModel *model, const AudioAinrHead *head,
                           AudioArena *arena) {
    AudioDfnDims *dims = &model->dims;
    for (int i = 0; i < head->n_conv; ++i) {
        int ret = load_conv(f, &model->conv[i], arena, model->luts, (size_t)head->n_lut);
        if (ret != AUDIO_OK) {
            return ret;
        }
        int in_height;
        if (i == 0) in_height = head->bands;
        else if (i < 3) in_height = dims->enc_f[i - 1];
        else if (i == 3) in_height = dims->enc_f[2];
        else if (i < 6) in_height = dims->dec_f[i - 4];
        else in_height = dims->dec_f[2];
        const int up_height = model->conv[i].up ? in_height * 2 : in_height;
        const int out_height =
            out_dim(up_height, model->conv[i].kh, model->conv[i].pad_h,
                    model->conv[i].stride_h);
        if (out_height <= 0) return AUDIO_AINR_ERROR_FORMAT;
        if (i < 3) {
            dims->enc_ch[i] = model->conv[i].cout;
            dims->enc_f[i] = out_height;
        } else if (i < 6) {
            dims->dec_ch[i - 3] = model->conv[i].cout;
            dims->dec_f[i - 3] = out_height;
        } else {
            dims->mask_f = out_height;
        }
    }
    return AUDIO_OK;
}

/* 校验 GRU 通道布局，并读取全部 GRU 层。
 * 参数：f 参数包文件；model_module 目标模型；head 头部；arena 内存池。
 * 返回：AUDIO_OK 成功；布局非法返回 AUDIO_AINR_ERROR_FORMAT；读取失败返回 AUDIO_AINR_ERROR_IO；
 *       内存不足返回 AUDIO_AINR_ERROR_MEM。 */
static int ainr_load_grus(FILE *f, AudioAinrModel *model, const AudioAinrHead *head,
                          AudioArena *arena) {
    AudioDfnDims *dims = &model->dims;
    const int cpg = dims->enc_ch[2] / head->groups;
    if (cpg <= 0 || dims->enc_f[2] <= 0) return AUDIO_AINR_ERROR_FORMAT;
    dims->cmax = cpg * dims->enc_f[2];
    if (dims->hidden > dims->cmax) dims->cmax = dims->hidden;
    /* GRU 输出按 [groups*hidden] 存储，解码器首层按 [cpg][enc_f] 解释，二者必须一致。 */
    if (dims->groups * dims->hidden != cpg * dims->enc_f[2] || model->conv[3].cin != cpg) {
        return AUDIO_AINR_ERROR_FORMAT;
    }
    for (int i = 0; i < head->n_gru; ++i) {
        int ret = load_gru(f, &model->gru[i], arena, model->luts, (size_t)head->n_lut);
        if (ret != AUDIO_OK) {
            return ret;
        }
        if (model->gru[i].cin != (i < head->groups ? cpg * dims->enc_f[2] : head->hidden)) {
            return AUDIO_AINR_ERROR_FORMAT;
        }
        if (i == 0) model->s_g = model->gru[i].s_g;
    }
    return AUDIO_OK;
}

/* 读取 DF 系数头（权重 + 偏置）。
 * 参数：f 参数包文件；model_module 目标模型；head 头部；arena 内存池。
 * 返回：AUDIO_OK 成功；格式非法返回 AUDIO_AINR_ERROR_FORMAT；读取失败返回 AUDIO_AINR_ERROR_IO；
 *       内存不足返回 AUDIO_AINR_ERROR_MEM。 */
static int ainr_load_df(FILE *f, AudioAinrModel *model, const AudioAinrHead *head,
                        AudioArena *arena) {
    int32_t meta[2];
    float params[3];
    if (rd(f, meta, sizeof(meta)) || rd(f, params, sizeof(params))) return AUDIO_AINR_ERROR_IO;
    if (meta[0] != model->dims.df_cout || meta[1] != head->groups * head->hidden) {
        return AUDIO_AINR_ERROR_FORMAT;
    }
    model->df.cout = meta[0];
    model->df.cin = meta[1];
    model->df.sw = params[0];
    model->df.s_in = params[1];
    model->df.s_out = params[2];
    if (model->df.s_out <= 0.0f) return AUDIO_AINR_ERROR_FORMAT;
    model->df.mult = model->df.sw * model->df.s_in / model->df.s_out;
    const size_t weight_bytes = (size_t)meta[0] * meta[1];
    model->df.w = (int8_t *)audio_arena_alloc(arena, weight_bytes);
    model->df.bias = (int32_t *)audio_arena_alloc(arena, (size_t)meta[0] * sizeof(int32_t));
    if (!model->df.w || !model->df.bias) return AUDIO_AINR_ERROR_MEM;
    if (rd(f, model->df.w, weight_bytes) ||
        rd(f, model->df.bias, (size_t)meta[0] * sizeof(int32_t))) {
        return AUDIO_AINR_ERROR_IO;
    }
    return AUDIO_OK;
}

/* 分配 GRU 隐状态与 g 历史环。
 * 参数：model_module 目标模型；arena 内存池。
 * 返回：AUDIO_OK 成功；内存不足返回 AUDIO_AINR_ERROR_MEM。 */
static int ainr_alloc_stream(AudioAinrModel *model, AudioArena *arena) {
    const AudioDfnDims *dims = &model->dims;
    const size_t state_bytes = (size_t)dims->n_layers * dims->groups * dims->hidden;
    const size_t hist_bytes = (size_t)AUDIO_STREAM_HIST * dims->groups * dims->hidden;
    model->hstate = (int8_t *)audio_arena_alloc(arena, state_bytes);
    model->ghist = (int8_t *)audio_arena_alloc(arena, hist_bytes);
    return (model->hstate && model->ghist) ? AUDIO_OK : AUDIO_AINR_ERROR_MEM;
}

int audio_ainr_init(AudioAinrModel *model_module, const char *path, AudioArena *arena) {
    int ret = audio_ainr_init_args_check(model_module, path, arena);
    if (ret != AUDIO_OK) {
        return ret;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open model: %s\n", path);
        return AUDIO_AINR_ERROR_IO;
    }
    AudioAinrHead head;
    ret = read_head(f, &head);
    if (ret != AUDIO_OK) {
        fprintf(stderr, "bad model header\n");
        fclose(f);
        return ret;
    }
    memset(model_module, 0, sizeof(*model_module));
    ainr_apply_head(model_module, &head);
    ret = ainr_alloc_tables(model_module, &head, arena);
    if (ret == AUDIO_OK) {
        ret = ainr_read_tables(f, model_module, &head);
    }
    if (ret == AUDIO_OK) {
        ainr_set_dims(model_module, &head);
        ret = ainr_load_convs(f, model_module, &head, arena);
    }
    if (ret == AUDIO_OK) {
        ret = ainr_load_grus(f, model_module, &head, arena);
    }
    if (ret == AUDIO_OK) {
        ret = ainr_load_df(f, model_module, &head, arena);
    }
    if (ret == AUDIO_OK) {
        ret = ainr_alloc_stream(model_module, arena);
    }
    fclose(f);
    if (ret != AUDIO_OK) {
        return ret;
    }
    audio_ainr_reset(model_module);
    return AUDIO_OK;
}

void audio_ainr_reset(AudioAinrModel *model_module) {
    if (!model_module) return;
    model_module->gru_next = 0;
    model_module->next_block = 0;
    if (model_module->hstate) {
        const size_t state_bytes = (size_t)model_module->dims.n_layers *
                                   model_module->groups * model_module->hidden;
        memset(model_module->hstate, 0, state_bytes);
    }
    if (model_module->ghist) {
        const size_t hist_bytes = (size_t)AUDIO_STREAM_HIST *
                                  model_module->groups * model_module->hidden;
        memset(model_module->ghist, 0, hist_bytes);
    }
    model_module->vad_noise_db = -200.0f;
    model_module->vad_hang = 0;
}

void audio_ainr_deinit(AudioAinrModel *model_module) {
    if (!model_module) return;
    memset(model_module, 0, sizeof(*model_module));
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

/* 单块前向的共享上下文：避免每个小步骤重复传参。 */
typedef struct {
    AudioAinrModel *model;
    AudioCommon *common;
    AudioDfnScratch *scratch;
    long long start;   /* 块起始绝对帧号 s */
    long long total;   /* 总帧数 T */
    int n_out;         /* 本块有效输出帧数 */
    int block;         /* 每块帧数 N */
    int enc_width;     /* 编码器宽度 EW */
    int dec_width;     /* 解码器宽度 DW */
    int n_freq;        /* 频点数 F */
    int bands;         /* ERB 带数 B */
    int groups;        /* GRU 组数 G */
    int hidden;        /* hidden 维度 */
    int layers;        /* 每层组数 nl */
    int cpg;           /* 每组通道数 */
    int enc_f;         /* 编码器末层频率 */
    int gru_ch;        /* groups*hidden */
} AinrStepCtx;

/* VAD：帧能量跟踪自适应噪声底，超底 6 dB 判语音并挂起 12 帧。
 * 参数：ctx 块上下文；frame 绝对帧号；power 该帧能量。
 * 返回：无（结果写入 common->vad / vad_frame）。 */
static void ainr_update_vad(AinrStepCtx *ctx, long long frame, float power) {
    AudioAinrModel *model = ctx->model;
    const float db = 10.0f * log10f(power + 1e-12f);
    if (model->vad_noise_db < -150.0f) {
        model->vad_noise_db = db;
    } else if (db < model->vad_noise_db) {
        model->vad_noise_db += 0.5f * (db - model->vad_noise_db);
    } else {
        model->vad_noise_db += 0.02f * (db - model->vad_noise_db);
    }
    int speech = db > model->vad_noise_db + 6.0f;
    if (speech) {
        model->vad_hang = 12;
    } else if (model->vad_hang > 0) {
        model->vad_hang--;
        speech = 1;
    }
    ctx->common->vad = speech;
    if (frame >= ctx->start && frame < ctx->start + ctx->n_out) {
        const int k = (int)(frame - ctx->start);
        ctx->common->vad_frame[k] = (unsigned char)speech;
        ctx->common->frame_pw[k] = power;
    }
}

/* 1) ERB 特征：帧 s-6 .. s+N+5，越界帧置 0（等价卷积零填充）。
 * 参数：ctx 块上下文（读谱环、写 f0 与 VAD）。
 * 返回：无。 */
static void ainr_erb_features(AinrStepCtx *ctx) {
    AudioAinrModel *model = ctx->model;
    AudioCommon *common = ctx->common;
    const int F = ctx->n_freq, B = ctx->bands, EW = ctx->enc_width;
    for (int j = 0; j < EW; ++j) {
        const long long frame = ctx->start - AUDIO_STREAM_HALO + j;
        if (frame < 0 || frame >= ctx->total) {
            for (int e = 0; e < B; ++e) ctx->scratch->f0[(size_t)e * EW + j] = 0;
            continue;
        }
        const int slot = (int)(frame % EW);
        const float *re = common->spec_re + (size_t)slot * F;
        const float *im = common->spec_im + (size_t)slot * F;
        float power = 0.0f;
        for (int f = 0; f < F; ++f) power += re[f] * re[f] + im[f] * im[f];
        ainr_update_vad(ctx, frame, power);
        for (int e = 0; e < B; ++e) {
            const float *erb_row = model->erb_M + (size_t)e * F;
            float acc = 0.0f;
            for (int f = 0; f < F; ++f) {
                const float xr = re[f], xi = im[f];
                acc += erb_row[f] * sqrtf(xr * xr + xi * xi);
            }
            const float feat =
                (logf(acc + model->erb_eps) - model->norm_mean) / model->norm_std;
            ctx->scratch->f0[(size_t)e * EW + j] =
                (int8_t)clamp_q((int)lrintf(feat / model->in_scale));
        }
    }
}

/* 2) 编码器：每层后清零越界列，等价逐层零填充；末层 requant 到 s_g。
 * 参数：ctx 块上下文。
 * 返回：无。 */
static void ainr_encode(AinrStepCtx *ctx) {
    AudioAinrModel *model = ctx->model;
    AudioDfnScratch *sc = ctx->scratch;
    const AudioDfnDims *dims = &model->dims;
    const long long frame0 = ctx->start - AUDIO_STREAM_HALO;
    audio_ainr_conv2d_i8(sc->f0, ctx->bands, ctx->enc_width, &model->conv[0], sc->f1);
    zero_oob_cols(sc->f1, dims->enc_ch[0] * dims->enc_f[0], ctx->enc_width, frame0, ctx->total);
    audio_ainr_conv2d_i8(sc->f1, dims->enc_f[0], ctx->enc_width, &model->conv[1], sc->f2);
    zero_oob_cols(sc->f2, dims->enc_ch[1] * dims->enc_f[1], ctx->enc_width, frame0, ctx->total);
    audio_ainr_conv2d_i8(sc->f2, dims->enc_f[1], ctx->enc_width, &model->conv[2], sc->f3);
    const size_t count = (size_t)dims->enc_ch[2] * ctx->enc_f * ctx->enc_width;
    const float ratio = model->conv[2].s_out / model->s_g;
    for (size_t i = 0; i < count; ++i) {
        sc->f3[i] = (int8_t)clamp_q((int)lrintf((float)sc->f3[i] * ratio));
    }
}

/* 3) 单帧 GRU：编码器特征 -> 各组各层递推 -> 写入 dec0 与 g 历史。
 * 参数：ctx 块上下文；frame 绝对帧号（仅处理真实帧）。
 * 返回：无。 */
static void ainr_gru_one_frame(AinrStepCtx *ctx, long long frame) {
    AudioAinrModel *model = ctx->model;
    AudioDfnScratch *sc = ctx->scratch;
    const int G = ctx->groups, Hd = ctx->hidden, nl = ctx->layers;
    const int cpg = ctx->cpg, encF = ctx->enc_f, EW = ctx->enc_width;
    const int j = (int)(frame - (ctx->start - AUDIO_STREAM_HALO));
    for (int g = 0; g < G; ++g) {
        int8_t *xg = sc->xin + (size_t)g * model->dims.cmax;
        for (int cl = 0; cl < cpg; ++cl) {
            const int ch = g * cpg + cl;
            for (int q = 0; q < encF; ++q) {
                xg[cl * encF + q] = sc->f3[((size_t)ch * encF + q) * EW + j];
            }
        }
    }
    for (int l = 0; l < nl; ++l) {
        for (int g = 0; g < G; ++g) {
            const int8_t *lin = (l == 0)
                ? (sc->xin + (size_t)g * model->dims.cmax)
                : (model->hstate + ((size_t)(l - 1) * G + g) * Hd);
            int8_t *state = model->hstate + ((size_t)l * G + g) * Hd;
            audio_ainr_gru_cell(lin, state, &model->gru[l * G + g], sc->zbuf, sc->rbuf,
                                sc->rhbuf, sc->nbuf, sc->cat);
        }
    }
    const int i = (int)(frame - (ctx->start - 3));
    for (int g = 0; g < G; ++g) {
        const int8_t *state = model->hstate + ((size_t)(nl - 1) * G + g) * Hd;
        if (i >= 0 && i < ctx->dec_width) {
            for (int jj = 0; jj < Hd; ++jj) {
                sc->dec0[(size_t)(g * Hd + jj) * ctx->dec_width + i] = state[jj];
            }
        }
        memcpy(model->ghist + (size_t)(frame % AUDIO_STREAM_HIST) * ctx->gru_ch +
                   (size_t)g * Hd,
               state, (size_t)Hd);
    }
}

/* 4) 组解码输入缓冲：先填历史段 [s-3, gru_next)，再逐帧跑 GRU。
 * 参数：ctx 块上下文。
 * 返回：无（更新 model->gru_next）。 */
static void ainr_gru_forward(AinrStepCtx *ctx) {
    AudioAinrModel *model = ctx->model;
    AudioDfnScratch *sc = ctx->scratch;
    const int gh = ctx->gru_ch, dw = ctx->dec_width;
    memset(sc->dec0, 0, (size_t)gh * dw);
    for (long long frame = ctx->start - 3; frame < model->gru_next; ++frame) {
        const int i = (int)(frame - (ctx->start - 3));
        if (i < 0 || i >= dw) continue;
        if (frame < 0 || frame >= ctx->total) continue;
        const int8_t *src = model->ghist + (size_t)(frame % AUDIO_STREAM_HIST) * gh;
        for (int ch = 0; ch < gh; ++ch) sc->dec0[(size_t)ch * dw + i] = src[ch];
    }
    for (long long frame = model->gru_next;
         frame <= ctx->start + ctx->block + 2 && frame < ctx->total; ++frame) {
        ainr_gru_one_frame(ctx, frame);
    }
    model->gru_next = ctx->start + ctx->block + 3;
}

/* 5) 解码器：三层卷积，中间层同样清零越界列，末层出 mask。
 * 参数：ctx 块上下文。
 * 返回：无。 */
static void ainr_decode(AinrStepCtx *ctx) {
    AudioAinrModel *model = ctx->model;
    AudioDfnScratch *sc = ctx->scratch;
    const AudioDfnDims *dims = &model->dims;
    const long long frame0 = ctx->start - 3;
    audio_ainr_conv2d_i8(sc->dec0, ctx->enc_f, ctx->dec_width, &model->conv[3], sc->dec1);
    zero_oob_cols(sc->dec1, dims->dec_ch[0] * dims->dec_f[0], ctx->dec_width, frame0,
                  ctx->total);
    audio_ainr_conv2d_i8(sc->dec1, dims->dec_f[0], ctx->dec_width, &model->conv[4], sc->dec2);
    zero_oob_cols(sc->dec2, dims->dec_ch[1] * dims->dec_f[1], ctx->dec_width, frame0,
                  ctx->total);
    audio_ainr_conv2d_i8(sc->dec2, dims->dec_f[1], ctx->dec_width, &model->conv[5], sc->dec3);
    audio_ainr_conv2d_i8(sc->dec3, dims->dec_f[2], ctx->dec_width, &model->conv[6], sc->mask);
}

/* ERB mask 上采样到线性频点。
 * 参数：ctx 块上下文；i 解码缓冲列索引。
 * 返回：无（写入 scratch->mask_lin）。 */
static void ainr_upsample_mask(AinrStepCtx *ctx, int i) {
    AudioAinrModel *model = ctx->model;
    AudioDfnScratch *sc = ctx->scratch;
    const int F = ctx->n_freq, B = ctx->bands;
    for (int f = 0; f < F; ++f) {
        float sum = 0.0f;
        for (int e = 0; e < B; ++e) {
            const float mask_value =
                (float)sc->mask[(size_t)e * ctx->dec_width + i] * model->mask_scale;
            sum += model->erb_M[(size_t)e * F + f] * mask_value;
        }
        float col = model->erb_col[f];
        if (col < 1e-8f) col = 1e-8f;
        sc->mask_lin[f] = sum / col;
    }
}

/* 单频点：低频走 5 阶复数深度滤波，高频用实 mask。
 * 参数：ctx 块上下文；k 输出帧索引；b 频点；out_re/out_im 输出。
 * 返回：无。 */
static void ainr_apply_bin(AinrStepCtx *ctx, int k, int b, float *out_re, float *out_im) {
    AudioAinrModel *model = ctx->model;
    AudioCommon *common = ctx->common;
    AudioDfnScratch *sc = ctx->scratch;
    const int F = ctx->n_freq, EW = ctx->enc_width;
    const long long t = ctx->start + k;
    if (b >= model->df_bins) {
        const float mask_value = sc->mask_lin[b];
        const int slot = (int)(t % EW);
        *out_re = mask_value * common->spec_re[(size_t)slot * F + b];
        *out_im = mask_value * common->spec_im[(size_t)slot * F + b];
        return;
    }
    float real_acc = 0.0f, imag_acc = 0.0f;
    for (int q = 0; q < model->df_order; ++q) {
        const long long ti = t - q;
        if (ti < 0) continue;
        const size_t base = ((size_t)q * model->df_bins + b) * 2;
        const float wr = (float)sc->dfy[base] * model->df_scale;
        const float wi = (float)sc->dfy[base + 1] * model->df_scale;
        const int slot = (int)(ti % EW);
        const float xr = common->spec_re[(size_t)slot * F + b];
        const float xi = common->spec_im[(size_t)slot * F + b];
        real_acc += wr * xr - wi * xi;
        imag_acc += wr * xi + wi * xr;
    }
    *out_re = real_acc;
    *out_im = imag_acc;
}

/* 6) 单帧深度滤波 / 高频实 mask，写输出谱并复核 VAD。
 * 参数：ctx 块上下文；k 本块输出帧索引。
 * 返回：无。 */
static void ainr_apply_frame(AinrStepCtx *ctx, int k) {
    AudioCommon *common = ctx->common;
    AudioDfnScratch *sc = ctx->scratch;
    const int F = ctx->n_freq;

    ainr_upsample_mask(ctx, k + 3);
    for (int kk = 0; kk < ctx->model->df.cin; ++kk) {
        sc->dfx[kk] = sc->dec0[(size_t)kk * ctx->dec_width + k + 3];
    }
    audio_ainr_linear_i8(sc->dfx, &ctx->model->df, sc->dfy);

    float *out_re = common->out_re + (size_t)k * F;
    float *out_im = common->out_im + (size_t)k * F;
    float out_power = 0.0f;
    for (int b = 0; b < F; ++b) {
        ainr_apply_bin(ctx, k, b, &out_re[b], &out_im[b]);
        out_power += out_re[b] * out_re[b] + out_im[b] * out_im[b];
    }
    out_im[0] = 0.0f;
    out_im[F - 1] = 0.0f;

    /* 噪声主导的帧不算语音，避免 AGC 把残余噪声抬到目标电平。 */
    if (common->vad_frame[k] && out_power < 0.25f * common->frame_pw[k]) {
        common->vad_frame[k] = 0;
    }
}

/* 旁路：把输入谱按帧拷到输出谱环，并令 VAD=1（无降噪时 AGC 仍可工作）。
 * 参数：common_module 提供输入/输出谱环；start 块起始帧；nf 本块帧数。
 * 返回：无。 */
static void ainr_bypass_block(AudioCommon *common_module, long long start, int nf) {
    const int F = common_module->n_freq;
    for (int k = 0; k < nf; ++k) {
        const int slot = (int)((start + k) % common_module->enc_width);
        memcpy(common_module->out_re + (size_t)k * F,
               common_module->spec_re + (size_t)slot * F, (size_t)F * sizeof(float));
        memcpy(common_module->out_im + (size_t)k * F,
               common_module->spec_im + (size_t)slot * F, (size_t)F * sizeof(float));
        common_module->vad_frame[k] = 1;
    }
    common_module->vad = 1;
}

/* 块处理完成后推进块指针与就绪帧数。 */
static void ainr_finish_block(AudioAinrModel *model_module, AudioCommon *common_module,
                              long long start, int n_out) {
    model_module->next_block = start + n_out;
    common_module->ready_frames = start + n_out;
    common_module->vad = common_module->vad_frame[n_out - 1];
    common_module->spec_count -= n_out;
    if (common_module->spec_count < 0) common_module->spec_count = 0;
}

/* 计算本拍可处理的块区间：返回可处理帧数（<= block_frames），0 表示本拍没有可处理块。
 * 参数：model_module 提供块指针；common_module 提供帧数与输出谱环占用；
 *       start 输出块起始绝对帧号。
 * 返回：可处理帧数；条件不足返回 0。 */
static int ainr_block_ready(const AudioAinrModel *model_module,
                            const AudioCommon *common_module, long long *start) {
    const long long total = common_module->frames_produced;
    const long long s = model_module->next_block;
    *start = s;
    if (s < 0 || s >= total) return 0;
    /* 上一块的输出谱还没合成完，先不覆盖输出谱环 */
    if (common_module->synth_frame < s) return 0;
    const int block = common_module->block_frames;
    const long long avail = total - s;
    /* 非冲刷阶段：等块尾所需的上下文帧全部产出 */
    if (!common_module->input_done && avail < (long long)block + AUDIO_STREAM_HALO) return 0;
    return avail < (long long)block ? (int)avail : block;
}

int audio_ainr_apply(AudioAinrModel *model_module, AudioCommon *common_module,
                     float *scratch) {
    int ret = audio_ainr_apply_args_check(model_module, common_module, scratch);
    if (ret != AUDIO_OK) {
        return ret;
    }

    long long s = 0;
    const int n_out = ainr_block_ready(model_module, common_module, &s);
    if (n_out <= 0) return AUDIO_OK;
    const int block = common_module->block_frames;

    AudioDfnScratch sc;
    scratch_layout(&model_module->dims, block, (uint8_t *)scratch, &sc);

    AinrStepCtx ctx;
    ctx.model = model_module;
    ctx.common = common_module;
    ctx.scratch = &sc;
    ctx.start = s;
    ctx.total = common_module->frames_produced;
    ctx.n_out = n_out;
    ctx.block = block;
    ctx.enc_width = common_module->enc_width;
    ctx.dec_width = common_module->dec_width;
    ctx.n_freq = model_module->n_freq;
    ctx.bands = model_module->bands;
    ctx.groups = model_module->groups;
    ctx.hidden = model_module->hidden;
    ctx.layers = model_module->dims.n_layers;
    ctx.cpg = model_module->dims.enc_ch[2] / model_module->groups;
    ctx.enc_f = model_module->dims.enc_f[2];
    ctx.gru_ch = model_module->groups * model_module->hidden;

    ainr_erb_features(&ctx);
    ainr_encode(&ctx);
    ainr_gru_forward(&ctx);
    ainr_decode(&ctx);
    for (int k = 0; k < n_out; ++k) ainr_apply_frame(&ctx, k);
    ainr_finish_block(model_module, common_module, s, n_out);
    return AUDIO_OK;
}

int audio_ainr_bypass(AudioAinrModel *model_module, AudioCommon *common_module) {
    if (!model_module || !common_module) return AUDIO_AINR_ERROR_PARAM;
    if (!common_module->spec_re || !common_module->out_re) return AUDIO_AINR_ERROR_PARAM;

    long long s = 0;
    const int n_out = ainr_block_ready(model_module, common_module, &s);
    if (n_out <= 0) return AUDIO_OK;
    ainr_bypass_block(common_module, s, n_out);
    ainr_finish_block(model_module, common_module, s, n_out);
    return AUDIO_OK;
}
