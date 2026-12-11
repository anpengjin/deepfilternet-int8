#ifndef AUDIO_API_H
#define AUDIO_API_H

/* 统一前缀：audio_ + 模块前缀(api_)
 * 对外统一 API：内存池尺寸查询、初始化、逐 10 ms 流式处理、尾部排空、反初始化。
 *
 * 生命周期（调用方视角）：
 *   1) 确定单次处理上限 max_samples（仅用于入参校验，不影响内存池大小）；
 *   2) audio_api_get_size 得到内存池字节数（只取决于模型与 block_frames）；
 *   3) 调用方一次性分配连续内存池（16 字节对齐）；
 *   4) audio_api_init 在各模块间统一切分内存，完成参数加载与初始化；
 *   5) 每 10 ms 调一次 audio_api_apply（传入一个 hop 的样本），取本次产出；收尾时
 *      反复调用 audio_api_flush 直到返回 0（运行期零 malloc）；
 *   6) audio_api_deinit 清理句柄，随后由调用方释放整块内存池。
 *
 * 流式语义：
 *   - 输入按 hop（10 ms = 160 点 @16 kHz）切分送入，FFT 模块缓存首发样本并补首部
 *     反射，凑满 512 点就做一帧 FFT；
 *   - 信号链为 FFT -> AINR（分块 int8 推理）-> iFFT -> AGC，每拍每段各推进一次；
 *   - 输出相对输入存在时延（反射 pad + 一帧 + 分块前视 block+HALO 帧），因此启动
 *     阶段 apply 可能返回 0；预热完成后每次进 hop 个样本、出 hop 个样本；
 *   - 输入送完后必须调用 audio_api_flush 排空尾部，最终产出总样本数等于输入总数。
 *
 * 常量内存：内部按 block_frames 帧分块流式推理，内存池大小与音频时长无关
 * （约 1.3 MB，含模型权重）。分块之间通过 GRU 隐状态与最近 6 帧 g 历史衔接，
 * 卷积上下文由每块前后各 6 帧的重叠区提供，结果与整段推理一致。
 *
 * 说明：本 API 不拥有内存池，deinit 不会 free 调用方传入的 pool。
 * 模块化约定：每个算法模块（stft / ainr / agc）都提供 get_size + get_scratch_size +
 * init + apply + deinit；本层只负责参数保护性校验与编排调用。 */

#include <stddef.h>

#include "audio_error.h"

typedef struct {
    const char *model_path; /* int8 参数包路径 */
    int max_samples;        /* 配置合法性字段（要求为正），不参与容量计算 */
    int block_frames;       /* 每块帧数；0 表示使用默认值 32（10 ms/帧 → 320 ms/块） */
    int ainr_flag;          /* 1：启用 int8 降噪；0：旁路（输入谱直接送合成） */
    int agc_flag;           /* 1：启用电平自动增益；0：关闭 */
} AudioApiConfig;

/* 不透明句柄，实际结构体定义在 audio_api.c，分配于调用方提供的内存池内。 */
typedef struct AudioApi AudioApi;

/* 计算完整初始化所需的连续内存池字节数（模块结构、模型参数、流式缓存与 scratch）。
 * 参数：cfg 必须包含合法的 model_path 与 max_samples(>0)。
 * 返回：AUDIO_OK 成功并将字节数写入 *bytes；否则为 AUDIO_API_ERROR_PARAM /
 *       AUDIO_API_ERROR_MEM，或“AUDIO_API_ERROR_BASE + 子模块错误码”的叠加码
 *       （如 -11001 表示 FFT 模块参数错误）。 */
int audio_api_get_size(const AudioApiConfig *cfg, size_t *bytes);

/* 在调用方内存池上初始化所有模块。
 * 参数：out_api 输出句柄（指向 pool 内部）；pool 必须 16 字节对齐且大小 >= get_size；
 *       pool_size 为 pool 实际字节数；cfg 同 get_size。
 * 返回：AUDIO_OK 成功；其余为错误码（参数非法、pool 过小、模型文件损坏等）。 */
int audio_api_init(AudioApi **out_api, void *pool, size_t pool_size, const AudioApiConfig *cfg);

/* 返回模型帧移 hop（16 kHz 下 10 ms = 160 点），供调用方按拍切分输入。
 * 参数：api_module 已初始化。
 * 返回：hop 采样点数；句柄为空返回 AUDIO_API_ERROR_PARAM。 */
int audio_api_hop(const AudioApi *api_module);

/* 处理一拍单声道 float PCM：FFT 缓存拼帧 -> 分块 int8 DeepFilterNet -> iSTFT -> AGC。
 * 参数：api_module 已初始化；input 本次输入样本，n_samples 为 1..hop；out 至少 hop 个 float。
 * 返回：本次实际产出的样本数（>=0，预热阶段可为 0）；失败返回
 *       AUDIO_API_ERROR_PARAM 或叠加码（AUDIO_API_ERROR_BASE + 子模块错误码）。 */
int audio_api_apply(AudioApi *api_module, const float *input, int n_samples, float *out);

/* 排空尾部：首次调用送入尾部反射，之后逐拍合成剩余帧与尾部样本。
 * 参数：out 输出缓冲，out_cap 为容量（建议 >= hop + pad）。
 * 返回：>0 本次产出样本数；0 表示已排空；负数为 AUDIO_API_ERROR_PARAM 或叠加码
 *       （AUDIO_API_ERROR_BASE + 子模块错误码）。
 * 用法：输入送完后循环调用，把每次产出的样本追加到输出尾部，直到返回 0。 */
int audio_api_flush(AudioApi *api_module, float *out, int out_cap);

/* 反初始化：清理各模块状态并清空句柄。内存池由调用方统一释放。
 * 参数：api_module 可为 NULL。 */
void audio_api_deinit(AudioApi *api_module);

#endif
