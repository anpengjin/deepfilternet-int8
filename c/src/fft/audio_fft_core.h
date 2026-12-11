#ifndef AUDIO_FFT_CORE_H
#define AUDIO_FFT_CORE_H

/* 统一前缀：audio_ + 模块前缀(fft_)
 * 基 2 复数 FFT 内核，供 STFT/iSTFT 复用。 */

/* 原地基 2 Cooley-Tukey FFT。
 * 参数：real/imag 长度均为 n_fft 的实部/虚部数组（原地修改）；
 *       n_fft    变换点数，必须为 2 的幂；
 *       inverse  0 正向变换（e^{-j2πkn/N}），非 0 逆向变换并除以 n_fft。
 * 返回：无。n_fft 非法时不做任何操作（由调用方保证参数合法）。 */
void audio_fft_radix2(float *real, float *imag, int n_fft, int inverse);

#endif
