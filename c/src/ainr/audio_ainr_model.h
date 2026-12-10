#ifndef AUDIO_AINR_MODEL_H
#define AUDIO_AINR_MODEL_H

/* 统一前缀：audio_ + 模块前缀(ainr_)
 * DeepFilterNet int8 模型：参数包加载、内存规划与前向推理。
 *
 * 前向流程（全部在 int8 域）：
 *   复数谱 -> ERB 特征 -> 编码器(3 conv) -> 频率压缩到 4
 *          -> 分组 GRU(2 组 x 2 层) -> 解码器(3 conv, 频率上采样到 32)
 *          -> mask 头(sigmoid) 与 DF 系数头 -> ERB mask 上采样
 *          -> 低频 5 阶复数深度滤波 / 高频实 mask -> 输出复数谱
 *
 * 内存模型：
 *   - audio_ainr_get_size 扫描参数包，返回常驻数据（结构体 + 权重 + ERB + LUT）池字节数，
 *     同时把前向 scratch 需求写入 meta->scratch_bytes；
 *   - audio_ainr_init 按同一顺序从内存池分配并加载；
 *   - audio_ainr_process 不分配内存，只用调用方 scratch。 */

#include "audio_ainr_nn.h"
#include "audio_common.h"
#include "audio_mem.h"

/* 由参数包推导出的层维度，用于 scratch 布局。 */
typedef struct {
    int bands, n_freq, groups, hidden;
    int enc_ch[3], enc_f[3]; /* 编码器 3 层输出通道/频率 */
    int dec_ch[3], dec_f[3]; /* 解码器 3 层输出通道/频率 */
    int mask_f;              /* mask 头输出频率（=bands） */
    int df_cout;             /* DF 系数头输出通道 */
    int cmax;                /* GRU 每组最大输入维度 */
    int n_layers;            /* GRU 层数 */
} AudioDfnDims;

typedef struct {
    int n_conv, n_gru, groups, hidden, bands, df_order, df_bins;
    int n_fft, hop, n_freq;
    float norm_mean, norm_std;
    float in_scale, mask_scale, df_scale, erb_eps, s_g;
    float *erb_M;   /* [bands][n_freq] */
    float *erb_col; /* [n_freq] */
    int n_lut;
    int8_t *luts;   /* [n_lut][256] */
    AudioAinrConv *conv;  /* [n_conv] */
    AudioAinrGRU *gru;    /* [n_gru] */
    AudioAinrLinear df;   /* 深度滤波系数头 */
    AudioDfnDims dims;
    int max_frames;
} AudioAinrModel;

typedef struct {
    int n_conv, n_gru, groups, hidden, bands, df_order, df_bins;
    int n_fft, hop, n_freq;
    int max_frames;       /* = 1 + max_samples/hop */
    int channels;         /* 最大通道数（调试用） */
    size_t bytes;         /* 常驻数据所需池字节数 */
    size_t scratch_bytes; /* 前向所需临时区字节数 */
} AudioAinrMeta;

/* 扫描 int8 参数包并计算初始化所需内存（常驻部分）与前向 scratch。
 * 参数：path 参数包路径；max_samples 单次处理最大采样点数；
 *       meta 输出模型维度信息（可为 NULL）；bytes 输出常驻字节数。
 * 返回：0 成功；文件损坏/版本不匹配/参数非法返回 -1。 */
int audio_ainr_get_size(const char *path, int max_samples, AudioAinrMeta *meta, size_t *bytes);

/* 返回前向所需临时工作区字节数（由 audio_ainr_get_size 预先计算）。
 * 参数：meta 来自 audio_ainr_get_size；bytes 输出字节数。
 * 返回：0 成功；meta 非法返回 -1。 */
int audio_ainr_get_scratch_size(const AudioAinrMeta *meta, size_t *bytes);

/* 在内存池上初始化模型：读取参数包、分配层结构与权重。
 * 参数：m 调用方提供的模型结构体；path 参数包；max_samples 单次最大采样点数；
 *       arena 已初始化的内存池。
 * 返回：0 成功；文件损坏或内存不足返回 -1。失败时由调用方回收整池即可。 */
int audio_ainr_init(AudioAinrModel *m, const char *path, int max_samples, AudioArena *arena);

/* 清空模型句柄（不释放内存池）。参数 m 可为 NULL。 */
void audio_ainr_deinit(AudioAinrModel *m);

/* 整段前向：读 common->spec_re/spec_im，写 common->out_re/out_im。
 * 参数：m 已初始化模型；common 共享上下文；scratch 临时工作区（大小见 meta->scratch_bytes）。
 * 返回：0 成功；参数非法、维度不匹配或帧数越界返回 -1。 */
int audio_ainr_process(const AudioAinrModel *m, AudioCommon *common, float *scratch);

#endif
