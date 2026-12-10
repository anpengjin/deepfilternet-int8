#include "audio_wav_io.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* 读取一个小端 uint16，成功返回 0。 */
static int read_u16(FILE *f, uint16_t *v) { return fread(v, 2, 1, f) == 1 ? 0 : -1; }
/* 读取一个小端 uint32，成功返回 0。 */
static int read_u32(FILE *f, uint32_t *v) { return fread(v, 4, 1, f) == 1 ? 0 : -1; }

/* 实现见头文件说明：解析 RIFF/WAVE 块，仅接受单声道 16-bit PCM。 */

int audio_wav_read_mono16(const char *path, float **out, int *n_samples, int *sample_rate) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open wav: %s\n", path);
        return -1;
    }
    char id[4];
    uint32_t sz;
    if (fread(id, 1, 4, f) != 4 || memcmp(id, "RIFF", 4) != 0) {
        fclose(f);
        fprintf(stderr, "not a RIFF file\n");
        return -1;
    }
    if (read_u32(f, &sz) != 0) { fclose(f); return -1; }
    if (fread(id, 1, 4, f) != 4 || memcmp(id, "WAVE", 4) != 0) {
        fclose(f);
        fprintf(stderr, "not a WAVE file\n");
        return -1;
    }
    uint16_t fmt = 0, ch = 0, bits = 0;
    uint32_t rate = 0, data_size = 0;
    long data_off = -1;
    for (;;) {
        if (fread(id, 1, 4, f) != 4) break;
        if (read_u32(f, &sz) != 0) break;
        if (memcmp(id, "fmt ", 4) == 0) {
            uint16_t block_align;
            uint32_t byte_rate;
            if (read_u16(f, &fmt) || read_u16(f, &ch) || read_u32(f, &rate) ||
                read_u32(f, &byte_rate) || read_u16(f, &block_align) || read_u16(f, &bits)) {
                break;
            }
            if (sz > 16) fseek(f, (long)(sz - 16 + (sz & 1)), SEEK_CUR);
        } else if (memcmp(id, "data", 4) == 0) {
            data_off = ftell(f);
            data_size = sz;
            fseek(f, (long)(sz + (sz & 1)), SEEK_CUR);
        } else {
            fseek(f, (long)(sz + (sz & 1)), SEEK_CUR);
        }
    }
    if (data_off < 0 || fmt != 1 || ch != 1 || bits != 16) {
        fclose(f);
        fprintf(stderr, "expect mono 16-bit PCM (got fmt=%u ch=%u bits=%u)\n", fmt, ch, bits);
        return -1;
    }
    int n = (int)(data_size / 2);
    int16_t *buf = (int16_t *)malloc((size_t)n * 2);
    if (!buf) { fclose(f); return -1; }
    fseek(f, data_off, SEEK_SET);
    if (fread(buf, 2, (size_t)n, f) != (size_t)n) {
        free(buf);
        fclose(f);
        fprintf(stderr, "truncated wav data\n");
        return -1;
    }
    fclose(f);
    *out = (float *)malloc((size_t)n * sizeof(float));
    for (int i = 0; i < n; ++i) (*out)[i] = (float)buf[i] / 32768.0f;
    free(buf);
    *n_samples = n;
    *sample_rate = (int)rate;
    return 0;
}

int audio_wav_write_mono16(const char *path, const float *x, int n_samples, int sample_rate) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "cannot write wav: %s\n", path);
        return -1;
    }
    uint32_t data_bytes = (uint32_t)n_samples * 2;
    uint32_t riff = 36 + data_bytes;
    uint32_t rate = (uint32_t)sample_rate;
    uint16_t one = 1, bits = 16, block = 2;
    uint32_t byte_rate = rate * 2;
    fwrite("RIFF", 1, 4, f);
    fwrite(&riff, 4, 1, f);
    fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f);
    uint32_t fs = 16;
    fwrite(&fs, 4, 1, f);
    uint16_t pcm = 1;
    fwrite(&pcm, 2, 1, f);
    fwrite(&one, 2, 1, f);
    fwrite(&rate, 4, 1, f);
    fwrite(&byte_rate, 4, 1, f);
    fwrite(&block, 2, 1, f);
    fwrite(&bits, 2, 1, f);
    fwrite("data", 1, 4, f);
    fwrite(&data_bytes, 4, 1, f);
    int16_t *buf = (int16_t *)malloc((size_t)n_samples * 2);
    if (!buf) { fclose(f); return -1; }
    for (int i = 0; i < n_samples; ++i) {
        float v = x[i];
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        long s = lrintf(v * 32767.0f);
        if (s > 32767) s = 32767;
        if (s < -32768) s = -32768;
        buf[i] = (int16_t)s;
    }
    fwrite(buf, 2, (size_t)n_samples, f);
    free(buf);
    fclose(f);
    return 0;
}
