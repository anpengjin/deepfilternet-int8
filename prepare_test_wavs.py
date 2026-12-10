"""把 VoiceBank-DEMAND 测试集重采样为 16kHz PCM16，供 C 程序读取。"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

from denoise.config import DATA_ROOT, WORK_DIR


def load16k(path, sr=16000):
    x, sr0 = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr0 != sr:
        g = np.gcd(sr0, sr)
        x = resample_poly(x, sr // g, sr0 // g).astype(np.float32)
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--out", type=str, default=str(WORK_DIR / "test16k"))
    args = p.parse_args()

    out = Path(args.out)
    noisy_out, clean_out = out / "noisy", out / "clean"
    noisy_out.mkdir(parents=True, exist_ok=True)
    clean_out.mkdir(parents=True, exist_ok=True)

    clean_root = DATA_ROOT / "clean_testset_wav"
    noisy_root = DATA_ROOT / "noisy_testset_wav"
    names = sorted(p.name for p in noisy_root.glob("*.wav"))[:args.limit]
    for n in tqdm(names, ncols=80):
        noisy = load16k(noisy_root / n)
        clean = load16k(clean_root / n)
        m = min(len(noisy), len(clean))
        sf.write(noisy_out / n, noisy[:m], 16000, subtype="PCM_16")
        sf.write(clean_out / n, clean[:m], 16000, subtype="PCM_16")
    print(f"wrote {len(names)} pairs -> {out}")


if __name__ == "__main__":
    main()
