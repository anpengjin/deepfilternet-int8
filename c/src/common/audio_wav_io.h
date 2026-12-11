#ifndef AUDIO_WAV_IO_H
#define AUDIO_WAV_IO_H

/* 统一前缀：audio_ + 模块前缀(wav_)
 * 16 kHz 单声道 PCM16 WAV 读写。
 *
 * 说明：WAV IO 只出现在 CLI 的外围（处理前后各一次），不属于实时算法链路，
 *       因此内部仍使用独立堆分配；算法模块的内存统一由 audio_api 内存池管理。 */

/* 读取单声道 16-bit PCM WAV，并转换为 [-1, 1] 的 float 采样。
 * 参数：path   WAV 文件路径；
 *       out    输出缓冲区指针（函数内 malloc，调用方负责 free）；
 *       n_samples 输出采样点数；
 *       sample_rate 输出采样率。
 * 返回：AUDIO_OK 成功；打开/读取失败返回 AUDIO_WAV_ERROR_IO，头字段非法返回 AUDIO_WAV_ERROR_FORMAT，
 *       非 PCM16/非单声道返回 AUDIO_WAV_ERROR_UNSUPPORTED，内存不足返回 AUDIO_WAV_ERROR_MEM。 */
int audio_wav_read_mono16(const char *path, float **out, int *n_samples, int *sample_rate);

/* 将 float 采样写为单声道 16-bit PCM WAV（超出 [-1,1] 自动截断）。
 * 参数：path 输出路径；samples 采样数据；n_samples 采样点数；sample_rate 采样率。
 * 返回：AUDIO_OK 成功；文件创建失败返回 AUDIO_WAV_ERROR_IO，内存不足返回 AUDIO_WAV_ERROR_MEM。 */
int audio_wav_write_mono16(const char *path, const float *samples, int n_samples,
                           int sample_rate);

#endif
