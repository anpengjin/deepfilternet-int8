#ifndef AUDIO_API_H
#define AUDIO_API_H

/* 统一前缀：audio_ + 模块前缀(api_)
 * 对外统一 API：内存池尺寸查询、初始化、逐帧/整段处理、反初始化。
 *
 * 生命周期（调用方视角）：
 *   1) 读取输入音频，确定单次最大采样点数 max_samples；
 *   2) audio_api_get_size 得到内存池字节数；
 *   3) 调用方一次性分配连续内存池（16 字节对齐）；
 *   4) audio_api_init 在各模块间统一切分内存，完成参数加载与初始化；
 *   5) 反复调用 audio_api_process 处理音频（运行期零 malloc）；
 *   6) audio_api_deinit 清理句柄，随后由调用方释放整块内存池。
 *
 * 说明：本 API 不拥有内存池，deinit 不会 free 调用方传入的 pool。
 * 模块化约定：每个算法模块（stft / ainr）都提供 get_size + get_scratch_size + init +
 * process + deinit；本层的 get_size/init/process 只负责参数保护性校验与编排调用，
 * 传入 (模块通道结构体, common 共享上下文, scratch 临时缓冲, 具体输入输出)，
 * 细节参数由模块内部读取，不重复实现模块逻辑。 */

#include <stddef.h>

typedef struct {
    const char *model_path; /* int8 参数包路径 */
    int max_samples;        /* 单次 process 允许的最大采样点数（16 kHz） */
} AudioApiConfig;

/* 不透明句柄，实际结构体定义在 audio_api.c，分配于调用方提供的内存池内。 */
typedef struct AudioApi AudioApi;

/* 计算完整初始化所需的连续内存池字节数（模块结构、模型参数、STFT/模型工作区等）。
 * 参数：cfg 必须包含合法的 model_path 与 max_samples(>0)。
 * 返回：0 成功并将字节数写入 *bytes；参数/模型文件非法返回 -1。 */
int audio_api_get_size(const AudioApiConfig *cfg, size_t *bytes);

/* 在调用方内存池上初始化所有模块。
 * 参数：out_api 输出句柄（指向 pool 内部）；pool 必须 16 字节对齐且大小 >= get_size；
 *       pool_size 为 pool 实际字节数；cfg 同 get_size。
 * 返回：0 成功；参数非法、pool 过小或模型文件损坏返回 -1。
 * 失败时 pool 内容可能被部分改写，调用方直接释放即可。 */
int audio_api_init(AudioApi **out_api, void *pool, size_t pool_size, const AudioApiConfig *cfg);

/* 处理一段单声道 float PCM：STFT -> DeepFilterNet int8 -> 复数 iSTFT。
 * 参数：api 已初始化；in/out 长度均为 n_samples；n_samples <= max_samples 且 > n_fft/2。
 * 返回：0 成功；参数非法或长度越界返回 -1。 */
int audio_api_process(AudioApi *api, const float *in, int n_samples, float *out);

/* 反初始化：清理各模块状态并清空句柄。内存池由调用方统一释放。
 * 参数：api 可为 NULL。 */
void audio_api_deinit(AudioApi *api);

#endif
