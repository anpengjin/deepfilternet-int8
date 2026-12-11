#include "audio_wav_io.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "audio_error.h"

/* 读取一个小端 uint16，成功返回 AUDIO_OK。 */
static int read_u16(FILE *f, uint16_t *v) {
    return fread(v, 2, 1, f) == 1 ? AUDIO_OK : AUDIO_WAV_ERROR_IO;
}
/* 读取一个小端 uint32，成功返回 AUDIO_OK。 */
static int read_u32(FILE *f, uint32_t *v) {
    return fread(v, 4, 1, f) == 1 ? AUDIO_OK : AUDIO_WAV_ERROR_IO;
}

/* 实现见头文件说明：解析 RIFF/WAVE 块，仅接受单声道 16-bit PCM。 */

/* 解析 RIFF/WAVE 头，输出采样率、data 偏移与长度。
 * 参数：f 已打开的 wav；sample_rate/data_off/data_size 输出。
 * 返回：AUDIO_OK 成功；读失败返回 AUDIO_WAV_ERROR_IO，头字段非法返回 AUDIO_WAV_ERROR_FORMAT，
 *       非单声道 16-bit PCM 返回 AUDIO_WAV_ERROR_UNSUPPORTED。 */
static int parse_wav_header(FILE *f, uint32_t *sample_rate, long *data_off,
                            uint32_t *data_size) {
    char id[4];
    uint32_t size;
    if (fread(id, 1, 4, f) != 4 || memcmp(id, "RIFF", 4) != 0) {
        fprintf(stderr, "not a RIFF file\n");
        return AUDIO_WAV_ERROR_FORMAT;
    }
    const int ret = read_u32(f, &size);
    if (ret != AUDIO_OK) {
        return ret;
    }
    if (fread(id, 1, 4, f) != 4 || memcmp(id, "WAVE", 4) != 0) {
        fprintf(stderr, "not a WAVE file\n");
        return AUDIO_WAV_ERROR_FORMAT;
    }
    uint16_t fmt = 0, channels = 0, bits = 0;
    uint32_t rate = 0, payload = 0;
    long offset = -1;
    for (;;) {
        if (fread(id, 1, 4, f) != 4) break;
        if (read_u32(f, &size) != 0) break;
        if (memcmp(id, "fmt ", 4) == 0) {
            uint16_t block_align;
            uint32_t byte_rate;
            if (read_u16(f, &fmt) || read_u16(f, &channels) || read_u32(f, &rate) ||
                read_u32(f, &byte_rate) || read_u16(f, &block_align) ||
                read_u16(f, &bits)) {
                break;
            }
            if (size > 16) fseek(f, (long)(size - 16 + (size & 1)), SEEK_CUR);
        } else if (memcmp(id, "data", 4) == 0) {
            offset = ftell(f);
            payload = size;
            fseek(f, (long)(size + (size & 1)), SEEK_CUR);
        } else {
            fseek(f, (long)(size + (size & 1)), SEEK_CUR);
        }
    }
    if (offset < 0 || fmt != 1 || channels != 1 || bits != 16) {
        fprintf(stderr, "expect mono 16-bit PCM (got fmt=%u ch=%u bits=%u)\n", fmt, channels,
                bits);
        return AUDIO_WAV_ERROR_UNSUPPORTED;
    }
    *sample_rate = rate;
    *data_off = offset;
    *data_size = payload;
    return AUDIO_OK;
}

/* 读 PCM16 数据并转成 float。
 * 参数：f 已打开的 wav；data_off/data_size 数据区；samples/n_samples 输出。
 * 返回：AUDIO_OK 成功；内存不足返回 AUDIO_WAV_ERROR_MEM，数据截断返回 AUDIO_WAV_ERROR_IO。 */
static int read_pcm16(FILE *f, long data_off, uint32_t data_size, float **samples,
                      int *n_samples) {
    const int count = (int)(data_size / 2);
    int16_t *buf = (int16_t *)malloc((size_t)count * 2);
    if (!buf) return AUDIO_WAV_ERROR_MEM;
    fseek(f, data_off, SEEK_SET);
    if (fread(buf, 2, (size_t)count, f) != (size_t)count) {
        free(buf);
        fprintf(stderr, "truncated wav data\n");
        return AUDIO_WAV_ERROR_IO;
    }
    float *out = (float *)malloc((size_t)count * sizeof(float));
    if (!out) {
        free(buf);
        return AUDIO_WAV_ERROR_MEM;
    }
    for (int i = 0; i < count; ++i) out[i] = (float)buf[i] / 32768.0f;
    free(buf);
    *samples = out;
    *n_samples = count;
    return AUDIO_OK;
}

int audio_wav_read_mono16(const char *path, float **out, int *n_samples, int *sample_rate) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open wav: %s\n", path);
        return AUDIO_WAV_ERROR_IO;
    }
    uint32_t rate = 0, payload = 0;
    long offset = 0;
    const int hdr = parse_wav_header(f, &rate, &offset, &payload);
    if (hdr != AUDIO_OK) {
        fclose(f);
        return hdr;
    }
    const int ret = read_pcm16(f, offset, payload, out, n_samples);
    fclose(f);
    if (ret != AUDIO_OK) {
        return ret;
    }
    *sample_rate = (int)rate;
    return AUDIO_OK;
}

int audio_wav_write_mono16(const char *path, const float *samples, int n_samples,
                           int sample_rate) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "cannot write wav: %s\n", path);
        return AUDIO_WAV_ERROR_IO;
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
    if (!buf) { fclose(f); return AUDIO_WAV_ERROR_MEM; }
    for (int i = 0; i < n_samples; ++i) {
        float value = samples[i];
        if (value > 1.0f) value = 1.0f;
        if (value < -1.0f) value = -1.0f;
        long s = lrintf(value * 32767.0f);
        if (s > 32767) s = 32767;
        if (s < -32768) s = -32768;
        buf[i] = (int16_t)s;
    }
    fwrite(buf, 2, (size_t)n_samples, f);
    free(buf);
    fclose(f);
    return AUDIO_OK;
}
