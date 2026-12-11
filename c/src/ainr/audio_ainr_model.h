#ifndef AUDIO_AINR_MODEL_H
#define AUDIO_AINR_MODEL_H

/* 统一前缀：audio_ + 模块前缀(ainr_)
 * DeepFilterNet int8 模型：参数包加载、常量内存流式前向。
 *
 * 流式前向（全部在 int8 域，按块推进）：
 *   对每个块起点 s（每次前进 block_frames 帧）：
 *     1) 取输入谱帧 [s-6, s+N+5]，算 ERB 特征（越界帧置 0，等价卷积零填充）；
 *     2) 编码器 3 个卷积在 N+12 帧上计算（只用中间有效帧）；
 *     3) 分组 GRU 逐帧递推，hidden 与最近 6 帧 g 跨块保留；
 *     4) 解码器 3 个卷积在 N+6 帧上计算；
 *     5) mask 头上采样 + DF 系数头 + 5 阶深度滤波，产出 N 帧输出复数谱。
 *
 * 内存模型（与音频时长无关）：
 *   - 结构体、权重、ERB 矩阵、LUT、GRU 状态与 g 历史在 init 时从内存池分配；
 *   - 逐块临时区由调用方 scratch 提供，大小只取决于 block_frames。 */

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
    int8_t *hstate;       /* [n_layers][groups][hidden] GRU 隐状态 */
    int8_t *ghist;        /* [AUDIO_STREAM_HIST][groups*hidden] g 历史环 */
    long long gru_next;   /* 下一个待处理的绝对帧号 */
    long long next_block; /* 下一个待处理的块起始帧号 */
    float vad_noise_db;   /* VAD：自适应噪声底（帧能量 dB） */
    int vad_hang;         /* VAD：语音挂起帧数（避免字间抖动） */
} AudioAinrModel;

typedef struct {
    int n_conv, n_gru, groups, hidden, bands, df_order, df_bins;
    int n_fft, hop, n_freq;
    int channels;   /* 最大通道数（调试用） */
    size_t bytes;   /* 常驻数据所需池字节数 */
    AudioDfnDims dims;
} AudioAinrMeta;

/* 扫描 int8 参数包并计算初始化所需内存（常驻部分）。
 * 参数：path 参数包路径；meta 输出模型维度信息（可为 NULL）；bytes 输出常驻字节数。
 * 返回：AUDIO_OK 成功；文件读写失败返回 AUDIO_AINR_ERROR_IO；
 *       参数包损坏/版本不匹配返回 AUDIO_AINR_ERROR_FORMAT；参数非法返回 AUDIO_AINR_ERROR_PARAM。 */
int audio_ainr_get_size(const char *path, AudioAinrMeta *meta, size_t *bytes);

/* 返回一个块所需临时工作区字节数。
 * 参数：meta 来自 audio_ainr_get_size；block_frames 每块帧数；bytes 输出字节数。 */
int audio_ainr_get_scratch_size(const AudioAinrMeta *meta, int block_frames, size_t *bytes);

/* 在内存池上初始化模型：读取参数包、分配层结构与权重、GRU 状态缓冲。 */
int audio_ainr_init(AudioAinrModel *model_module, const char *path, AudioArena *arena);

/* 清空模型句柄（不释放内存池）。 */
void audio_ainr_deinit(AudioAinrModel *model_module);

/* 复位流式状态：GRU 隐状态与 g 历史清零，帧指针归零。 */
void audio_ainr_reset(AudioAinrModel *model_module);

/* 频域处理入口：每次处理一个块，把降噪后的频谱写入输出谱环。
 * 参数：model_module 已初始化；common_module 提供输入/输出谱环与 VAD 缓冲；
 *       scratch 临时区。
 * 返回：AUDIO_OK 成功（或本拍无可处理块）；参数非法或维度不匹配返回 AUDIO_AINR_ERROR_PARAM。 */
int audio_ainr_apply(AudioAinrModel *model_module, AudioCommon *common_module,
                     float *scratch);

/* 旁路入口（不启降噪时使用）：跳过模型，把输入谱按块搬到输出谱环，VAD 置 1。
 * 参数：model_module 提供块指针；common_module 提供输入/输出谱环。
 * 返回：AUDIO_OK 成功（或本拍无可处理块）；参数非法返回 AUDIO_AINR_ERROR_PARAM。 */
int audio_ainr_bypass(AudioAinrModel *model_module, AudioCommon *common_module);

#endif
