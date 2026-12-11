#ifndef AUDIO_API_H
#define AUDIO_API_H

/* 统一前缀：audio_ + 模块前缀(api_)
 * 对外统一 API：内存池尺寸查询、初始化、整段处理、反初始化。
 *
 * 生命周期（调用方视角）：
 *   1) 确定单次处理上限 max_samples（仅用于入参校验，不影响内存池大小）；
 *   2) audio_api_get_size 得到内存池字节数（只取决于模型与 block_frames）；
 *   3) 调用方一次性分配连续内存池（16 字节对齐）；
 *   4) audio_api_init 在各模块间统一切分内存，完成参数加载与初始化；
 *   5) 调用 audio_api_process 处理音频（运行期零 malloc）；
 *   6) audio_api_deinit 清理句柄，随后由调用方释放整块内存池。
 *
 * 常量内存：内部按 block_frames 帧分块流式推理，内存池大小与音频时长无关
 * （约 1.3 MB，含模型权重）。分块之间通过 GRU 隐状态与最近 6 帧 g 历史衔接，
 * 卷积上下文由每块前后各 6 帧的重叠区提供，结果与整段推理一致。
 *
 * 说明：本 API 不拥有内存池，deinit 不会 free 调用方传入的 pool。
 * 模块化约定：每个算法模块（stft / ainr）都提供 get_size + get_scratch_size + init +
 * process + deinit；本层只负责参数保护性校验与编排调用。 */

#include <stddef.h>

typedef struct {
    const char *model_path; /* int8 参数包路径 */
    int max_samples;        /* 单次 process 允许的采样点数上限（16 kHz，仅校验） */
    int block_frames;       /* 每块帧数；0 表示使用默认值 32（10 ms/帧 → 320 ms/块） */
} AudioApiConfig;

/* 不透明句柄，实际结构体定义在 audio_api.c，分配于调用方提供的内存池内。 */
typedef struct AudioApi AudioApi;

/* 计算完整初始化所需的连续内存池字节数（模块结构、模型参数、流式缓存与 scratch）。
 * 参数：cfg 必须包含合法的 model_path 与 max_samples(>0)。
 * 返回：0 成功并将字节数写入 *bytes；参数/模型文件非法返回 -1。 */
int audio_api_get_size(const AudioApiConfig *cfg, size_t *bytes);

/* 在调用方内存池上初始化所有模块。
 * 参数：out_api 输出句柄（指向 pool 内部）；pool 必须 16 字节对齐且大小 >= get_size；
 *       pool_size 为 pool 实际字节数；cfg 同 get_size。
 * 返回：0 成功；参数非法、pool 过小或模型文件损坏返回 -1。 */
int audio_api_init(AudioApi **out_api, void *pool, size_t pool_size, const AudioApiConfig *cfg);

/* 处理一段单声道 float PCM：流式 STFT -> 分块 int8 DeepFilterNet -> 增量 iSTFT。
 * 参数：api 已初始化；in/out 长度均为 n_samples；n_samples <= max_samples 且 > n_fft/2。
 * 返回：0 成功；参数非法或长度越界返回 -1。 */
int audio_api_process(AudioApi *api, const float *in, int n_samples, float *out);

/* 反初始化：清理各模块状态并清空句柄。内存池由调用方统一释放。
 * 参数：api 可为 NULL。 */
void audio_api_deinit(AudioApi *api);

#endif
