#include "audio_fft_core.h"

#include <math.h>

#define AUDIO_FFT_PI 3.14159265358979323846

void audio_fft_radix2(float *re, float *im, int n, int inverse) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = 2.0 * AUDIO_FFT_PI / (double)len * (inverse ? 1.0 : -1.0);
        int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < half; ++k) {
                double a = ang * (double)k;
                float wr = (float)cos(a);
                float wi = (float)sin(a);
                int p = i + k;
                int q = p + half;
                float vr = re[q] * wr - im[q] * wi;
                float vi = re[q] * wi + im[q] * wr;
                re[q] = re[p] - vr;
                im[q] = im[p] - vi;
                re[p] += vr;
                im[p] += vi;
            }
        }
    }
    if (inverse) {
        float inv = 1.0f / (float)n;
        for (int i = 0; i < n; ++i) {
            re[i] *= inv;
            im[i] *= inv;
        }
    }
}
