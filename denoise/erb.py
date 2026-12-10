"""Slaney ERB 三角滤波器组。

DeepFilterNet 先用 ERB 把 257 个线性频点压成 32 个频带，网络的编码器在
32 个频带上做频率下采样。导出时把 M[bands, n_freq] 与 col[n_freq] 一起写进
参数包，C 端用同一份矩阵做「线性谱 -> ERB」与「mask_erb -> mask_lin」。
"""
import numpy as np


def hz_to_erb(f):
    return 21.4 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 229.0)


def erb_to_hz(e):
    return 229.0 * (np.power(10.0, np.asarray(e, dtype=np.float64) / 21.4) - 1.0)


def build_erb(n_freq: int, bands: int = 32, sr: int = 16000, n_fft: int = 512):
    """返回 (M, col)。

    M:   [bands, n_freq] float32，每行归一化到和为 1；
    col: [n_freq] float32，col[f] = sum_e M[e, f]，供 mask 上采样时做分母。
    """
    freqs = np.arange(n_freq, dtype=np.float64) * (sr / float(n_fft))
    # 用 bands+2 个 ERB 等距点确定每个三角滤波器的左/中/右边界
    e_pts = np.linspace(hz_to_erb(0.0), hz_to_erb(sr / 2.0), bands + 2)
    f_pts = erb_to_hz(e_pts)

    M = np.zeros((bands, n_freq), dtype=np.float64)
    for b in range(bands):
        lo, ce, hi = f_pts[b], f_pts[b + 1], f_pts[b + 2]
        down = (freqs - lo) / max(ce - lo, 1e-12)
        up = (hi - freqs) / max(hi - ce, 1e-12)
        w = np.maximum(0.0, np.minimum(down, up))
        s = w.sum()
        if s > 0:
            w = w / s
        M[b] = w
    col = M.sum(axis=0)
    return M.astype(np.float32), col.astype(np.float32)
