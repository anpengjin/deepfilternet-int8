/* 统一前缀：audio_ + 模块前缀(main)
 * CLI 示例：只负责参数解析、WAV 读写和内存池申请，所有算法细节由 audio_api 封装。
 *
 * 处理流程：
 *   WAV 读取 -> audio_api_get_size -> 申请内存池 -> audio_api_init
 *            -> 逐 hop 调用 audio_api_apply -> audio_api_flush 排空尾部
 *            -> WAV 写出 -> audio_api_deinit -> 释放内存池
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "audio_api.h"
#include "audio_error.h"
#include "audio_mem.h"
#include "audio_wav_io.h"

/* 打印命令行用法。
 * 参数：prog 为 argv[0]。 */
static void print_usage(const char *prog) {
    fprintf(stderr,
            "usage: %s model_int8.bin input16k.wav output.wav "
            "[block_frames] [ainr_flag] [agc_flag]\n"
            "  block_frames: 0/省略 = 默认 32 帧（320 ms）\n"
            "  ainr_flag   : 1 启用降噪（默认）/ 0 旁路\n"
            "  agc_flag    : 1 启用 AGC / 0 关闭（默认）\n",
            prog);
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

/* 读取 16 kHz 单声道输入，采样率不符直接失败。
 * 参数：path wav 路径；input/n_samples/sample_rate 输出。
 * 返回：AUDIO_OK 成功；I/O 失败返回对应错误码；采样率不符返回 AUDIO_APP_ERROR_UNSUPPORTED。 */
static int load_input(const char *path, float **input, int *n_samples, int *sample_rate) {
    int ret = audio_wav_read_mono16(path, input, n_samples, sample_rate);
    if (ret != AUDIO_OK) {
        return ret;
    }
    if (*sample_rate != 16000) {
        fprintf(stderr, "input must be 16 kHz (got %d). run prepare_test_wavs.py\n",
                *sample_rate);
        free(*input);
        *input = NULL;
        return AUDIO_APP_ERROR_UNSUPPORTED;
    }
    return AUDIO_OK;
}

/* 逐 hop 送入并排空尾部，产出样本追加到 output。
 * 参数：api_module 已初始化；input/n_samples 输入；output 输出缓冲（长度 n_samples）；
 *       produced 输出实际产出样本数。
 * 返回：AUDIO_OK 成功；各模块错误码原样上抛。 */
static int run_stream(AudioApi *api_module, const float *input, int n_samples,
                      float *output, int *produced) {
    const int hop = audio_api_hop(api_module);
    if (hop <= 0) return AUDIO_APP_ERROR_PARAM;

    int fed = 0;
    int produced_total = 0;
    while (fed < n_samples) {
        int count = n_samples - fed;
        if (count > hop) count = hop;
        const int got = audio_api_apply(api_module, input + fed, count,
                                        output + produced_total);
        if (got < 0) return got;
        fed += count;
        produced_total += got;
    }
    while (produced_total < n_samples) {
        const int got = audio_api_flush(api_module, output + produced_total,
                                        n_samples - produced_total);
        if (got < 0) return got;
        if (got == 0) break;
        produced_total += got;
    }
    *produced = produced_total;
    return AUDIO_OK;
}

/* 跑一遍完整流水线并写出 wav。
 * 参数：api_module 已初始化；input/n_samples 输入；sample_rate 采样率；
 *       out_path 输出路径。
 * 返回：AUDIO_OK 成功；处理或写盘失败返回对应错误码。 */
static int process_and_write(AudioApi *api_module, const float *input, int n_samples,
                             int sample_rate, const char *out_path) {
    float *output = (float *)malloc((size_t)n_samples * sizeof(float));
    if (!output) return AUDIO_APP_ERROR_MEM;

    const double t0 = (double)clock() / (double)CLOCKS_PER_SEC;
    int produced = 0;
    int ret = run_stream(api_module, input, n_samples, output, &produced);
    const double t1 = (double)clock() / (double)CLOCKS_PER_SEC;
    if (ret != AUDIO_OK) {
        free(output);
        return ret;
    }
    if (produced != n_samples) {
        fprintf(stderr, "sample count mismatch: produced %d, expected %d\n", produced,
                n_samples);
        free(output);
        return AUDIO_APP_ERROR_STATE;
    }
    printf("time: process=%.3fs  (%.2fs audio, %d hops)\n", t1 - t0,
           (double)n_samples / (double)sample_rate,
           (n_samples + audio_api_hop(api_module) - 1) / audio_api_hop(api_module));
    ret = audio_wav_write_mono16(out_path, output, n_samples, sample_rate);
    if (ret != AUDIO_OK) {
        free(output);
        return ret;
    }
    printf("wrote %s\n", out_path);
    free(output);
    return AUDIO_OK;
}

/* 程序入口：解析参数、准备音频、通过 API 完成降噪并输出 wav。
 * 参数：argc/argv 标准命令行参数。
 * 返回：EXIT_SUCCESS 成功；EXIT_FAILURE 参数或运行错误。 */
int main(int argc, char **argv) {
    if (argc < 4) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }
    float *input = NULL;
    int n_samples = 0, sample_rate = 0;
    int ret = load_input(argv[2], &input, &n_samples, &sample_rate);
    if (ret != AUDIO_OK) {
        fprintf(stderr, "read input failed: %s\n", audio_error_str(ret));
        return EXIT_FAILURE;
    }

    AudioApiConfig cfg;
    cfg.model_path = argv[1];
    cfg.max_samples = n_samples;
    cfg.block_frames = argc > 4 ? atoi(argv[4]) : 0; /* 0 = 默认 32 帧/块 */
    cfg.ainr_flag = argc > 5 ? atoi(argv[5]) : 1;    /* 默认启用降噪 */
    cfg.agc_flag = argc > 6 ? atoi(argv[6]) : 0;     /* 默认关闭 AGC */

    size_t pool_bytes = 0;
    ret = audio_api_get_size(&cfg, &pool_bytes);
    if (ret != AUDIO_OK) {
        fprintf(stderr, "audio_api_get_size failed: %s\n", audio_error_str(ret));
        free(input);
        return EXIT_FAILURE;
    }
    printf("pool: %.1f KB (constant, independent of %d samples)\n",
           (double)pool_bytes / 1024.0, n_samples);
    printf("flags: ainr=%d agc=%d block_frames=%d\n", cfg.ainr_flag, cfg.agc_flag,
           cfg.block_frames > 0 ? cfg.block_frames : 32);

    void *raw_pool = NULL;
    void *pool = alloc_aligned_pool(pool_bytes, &raw_pool);
    if (!pool) {
        fprintf(stderr, "out of memory for pool\n");
        free(input);
        return EXIT_FAILURE;
    }

    AudioApi *api_module = NULL;
    ret = audio_api_init(&api_module, pool, pool_bytes, &cfg);
    if (ret == AUDIO_OK) {
        ret = process_and_write(api_module, input, n_samples, sample_rate, argv[3]);
    }
    if (api_module) audio_api_deinit(api_module);
    free(raw_pool);
    free(input);
    if (ret != AUDIO_OK) {
        fprintf(stderr, "process failed: %s (code %d)\n", audio_error_str(ret), ret);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
