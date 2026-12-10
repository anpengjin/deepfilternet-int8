"""STFT / iSTFT 与评估指标。训练与导出共用同一前端，保证与 C 端一致。"""
import torch


def hann_window(cfg, device=None, dtype=torch.float32):
    return torch.hann_window(cfg.win, periodic=True, device=device, dtype=dtype)


def stft(x, cfg):
    """x: [B, L] -> complex spectrogram [B, F, T] (reflect padding, center=True)."""
    window = hann_window(cfg, device=x.device, dtype=x.dtype)
    return torch.stft(
        x,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop,
        win_length=cfg.win,
        window=window,
        center=True,
        pad_mode="reflect",
        normalized=False,
        return_complex=True,
    )


def istft(spec, length, cfg):
    """complex [B, F, T] -> waveform [B, L]."""
    window = hann_window(cfg, device=spec.device, dtype=torch.float32)
    return torch.istft(
        spec,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop,
        win_length=cfg.win,
        window=window,
        center=True,
        normalized=False,
        length=length,
    )


def si_sdr(est, ref, eps=1e-8):
    """scale-invariant SDR in dB, est/ref: [B, L]."""
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)
    proj = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps)
    target = proj * ref
    noise = est - target
    ratio = target.pow(2).sum(-1) / (noise.pow(2).sum(-1) + eps)
    return 10.0 * torch.log10(ratio + eps)


@torch.no_grad()
def log_mag_stats(wavs, cfg, max_items=200):
    """估计 log1p(magnitude) 的均值/标准差。wavs: list of 1-D tensors."""
    vals = []
    for w in wavs[:max_items]:
        m = stft(w.unsqueeze(0), cfg).abs()
        vals.append(torch.log1p(m).flatten())
    v = torch.cat(vals)
    return float(v.mean()), float(v.std())
