#include "audio_fft_core.h"

#include <math.h>

#define AUDIO_FFT_PI 3.14159265358979323846

void audio_fft_radix2(float *real, float *imag, int n_fft, int inverse) {
    for (int i = 1, j = 0; i < n_fft; ++i) {
        int bit = n_fft >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tmp_real = real[i]; real[i] = real[j]; real[j] = tmp_real;
            float tmp_imag = imag[i]; imag[i] = imag[j]; imag[j] = tmp_imag;
        }
    }
    for (int len = 2; len <= n_fft; len <<= 1) {
        double base_angle = 2.0 * AUDIO_FFT_PI / (double)len * (inverse ? 1.0 : -1.0);
        int half = len >> 1;
        for (int i = 0; i < n_fft; i += len) {
            for (int k = 0; k < half; ++k) {
                double angle = base_angle * (double)k;
                float twiddle_real = (float)cos(angle);
                float twiddle_imag = (float)sin(angle);
                int idx_a = i + k;
                int idx_b = idx_a + half;
                float prod_real = real[idx_b] * twiddle_real - imag[idx_b] * twiddle_imag;
                float prod_imag = real[idx_b] * twiddle_imag + imag[idx_b] * twiddle_real;
                real[idx_b] = real[idx_a] - prod_real;
                imag[idx_b] = imag[idx_a] - prod_imag;
                real[idx_a] += prod_real;
                imag[idx_a] += prod_imag;
            }
        }
    }
    if (inverse) {
        float scale = 1.0f / (float)n_fft;
        for (int i = 0; i < n_fft; ++i) {
            real[i] *= scale;
            imag[i] *= scale;
        }
    }
}
