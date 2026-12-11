/* 统一前缀：audio_ + 模块前缀(main)
 * CLI 示例：只负责参数解析、WAV 读写和内存池申请，所有算法细节由 audio_api 封装。
 *
 * 处理流程：
 *   WAV 读取 -> audio_api_get_size -> 申请内存池 -> audio_api_init
 *            -> audio_api_process -> WAV 写出 -> audio_api_deinit -> 释放内存池
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "audio_api.h"
#include "audio_mem.h"
#include "audio_wav_io.h"

/* 打印命令行用法。
 * 参数：prog 为 argv[0]。 */
static void print_usage(const char *prog) {
    fprintf(stderr, "usage: %s model_int8.bin input16k.wav output.wav\n", prog);
}

/* 申请一块至少 16 字节对齐的内存，返回对齐后指针，并通过 raw 返回原始指针用于释放。
 * 参数：bytes 需要的字节数；raw 输出 malloc 原始地址。
 * 返回：对齐后的地址；失败返回 NULL。 */
static void *alloc_aligned_pool(size_t bytes, void **raw) {
    void *p = malloc(bytes + AUDIO_MEM_ALIGN);
    if (!p) return NULL;
    *raw = p;
    uintptr_t addr = (uintptr_t)p;
    addr = (addr + (AUDIO_MEM_ALIGN - 1u)) & ~(uintptr_t)(AUDIO_MEM_ALIGN - 1u);
    return (void *)addr;
}

/* 程序入口：解析参数、准备音频、通过 API 完成降噪并输出 wav。
 * 参数：argc/argv 标准命令行参数。
 * 返回：0 成功；1 参数或运行错误。 */
int main(int argc, char **argv) {
    if (argc < 4) {
        print_usage(argv[0]);
        return 1;
    }
    const char *model_path = argv[1];
    const char *in_path = argv[2];
    const char *out_path = argv[3];

    /* 1) 读取 16 kHz 单声道 PCM16 输入 */
    float *input = NULL;
    int n_samples = 0, sr = 0;
    if (audio_wav_read_mono16(in_path, &input, &n_samples, &sr) != 0) return 1;
    if (sr != 16000) {
        fprintf(stderr, "input must be 16 kHz (got %d). run prepare_test_wavs.py\n", sr);
        free(input);
        return 1;
    }

    /* 2) 查询完整流水线所需内存池大小 */
    AudioApiConfig cfg;
    cfg.model_path = model_path;
    cfg.max_samples = n_samples;
    cfg.block_frames = argc > 4 ? atoi(argv[4]) : 0; /* 0 = 默认 32 帧/块 */
    size_t pool_bytes = 0;
    if (audio_api_get_size(&cfg, &pool_bytes) != 0) {
        fprintf(stderr, "audio_api_get_size failed\n");
        free(input);
        return 1;
    }
    printf("pool: %.1f KB (constant, independent of %d samples)\n",
           (double)pool_bytes / 1024.0, n_samples);

    /* 3) 一次性申请连续内存池（避免运行期碎片化） */
    void *raw_pool = NULL;
    void *pool = alloc_aligned_pool(pool_bytes, &raw_pool);
    if (!pool) {
        fprintf(stderr, "out of memory for pool\n");
        free(input);
        return 1;
    }

    /* 4) 初始化所有模块（参数加载 + 内存统一切分） */
    AudioApi *api = NULL;
    if (audio_api_init(&api, pool, pool_bytes, &cfg) != 0) {
        fprintf(stderr, "audio_api_init failed\n");
        free(raw_pool);
        free(input);
        return 1;
    }

    float *output = (float *)malloc((size_t)n_samples * sizeof(float));
    if (!output) {
        audio_api_deinit(api);
        free(raw_pool);
        free(input);
        return 1;
    }

    /* 5) 整段降噪处理（STFT -> int8 AINR -> iSTFT） */
    double t0 = (double)clock() / (double)CLOCKS_PER_SEC;
    int rc = audio_api_process(api, input, n_samples, output);
    double t1 = (double)clock() / (double)CLOCKS_PER_SEC;
    if (rc != 0) {
        fprintf(stderr, "audio_api_process failed\n");
        free(output);
        audio_api_deinit(api);
        free(raw_pool);
        free(input);
        return 1;
    }
    printf("time: process=%.3fs  (%.2fs audio)\n", t1 - t0, (double)n_samples / sr);

    /* 6) 写出 16 kHz PCM16 结果 */
    if (audio_wav_write_mono16(out_path, output, n_samples, sr) != 0) {
        free(output);
        audio_api_deinit(api);
        free(raw_pool);
        free(input);
        return 1;
    }
    printf("wrote %s\n", out_path);

    /* 7) 反初始化并统一释放内存池 */
    audio_api_deinit(api);
    free(raw_pool);
    free(input);
    free(output);
    return 0;
}
