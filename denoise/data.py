"""VoiceBank-DEMAND 成对数据读取：48kHz -> 16kHz，随机裁剪。"""
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

from .config import DATA_ROOT

PAIR_DIRS = {
    "train28": ("clean_trainset_28spk_wav", "noisy_trainset_28spk_wav"),
    "test": ("clean_testset_wav", "noisy_testset_wav"),
}


def _speaker(name: str) -> str:
    return name.split("_")[0]


class PairedWavs(Dataset):
    def __init__(self, split="train28", sr=16000, crop_sec=2.0,
                 train=True, exclude_speakers=(), max_items=None):
        clean_dir, noisy_dir = PAIR_DIRS[split]
        clean_root = DATA_ROOT / clean_dir
        noisy_root = DATA_ROOT / noisy_dir
        names = sorted(p.name for p in clean_root.glob("*.wav"))
        if exclude_speakers:
            ex = set(exclude_speakers)
            names = [n for n in names if _speaker(n) not in ex]
        if max_items:
            names = names[:max_items]
        self.items = [(clean_root / n, noisy_root / n) for n in names]
        self.sr = sr
        self.crop = int(round(crop_sec * sr))
        self.train = train
        self.rng = random.Random(1234)

    def __len__(self):
        return len(self.items)

    def _load(self, path):
        x, sr = sf.read(path, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != self.sr:
            g = np.gcd(sr, self.sr)
            x = resample_poly(x, self.sr // g, sr // g).astype(np.float32)
        return x

    def __getitem__(self, idx):
        clean_path, noisy_path = self.items[idx]
        clean = self._load(clean_path)
        noisy = self._load(noisy_path)
        n = min(len(clean), len(noisy))
        clean, noisy = clean[:n], noisy[:n]
        if len(clean) < self.crop:
            pad = self.crop - len(clean)
            clean = np.pad(clean, (0, pad))
            noisy = np.pad(noisy, (0, pad))
        if self.train:
            off = self.rng.randint(0, len(clean) - self.crop)
        else:
            off = max(0, (len(clean) - self.crop) // 2)
        clean = clean[off:off + self.crop]
        noisy = noisy[off:off + self.crop]
        return torch.from_numpy(noisy.copy()), torch.from_numpy(clean.copy())


class PairedEvalWavs(Dataset):
    """整段音频，用于验证/测试。"""

    def __init__(self, split="test", sr=16000, max_items=None, exclude_speakers=()):
        clean_dir, noisy_dir = PAIR_DIRS[split]
        clean_root = DATA_ROOT / clean_dir
        noisy_root = DATA_ROOT / noisy_dir
        names = sorted(p.name for p in clean_root.glob("*.wav"))
        if exclude_speakers:
            ex = set(exclude_speakers)
            names = [n for n in names if _speaker(n) not in ex]
        if max_items:
            names = names[:max_items]
        self.items = [(clean_root / n, noisy_root / n) for n in names]
        self.sr = sr

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        clean_path, noisy_path = self.items[idx]
        clean, sr1 = sf.read(clean_path, dtype="float32", always_2d=False)
        noisy, sr2 = sf.read(noisy_path, dtype="float32", always_2d=False)
        if clean.ndim > 1:
            clean = clean.mean(axis=1)
        if noisy.ndim > 1:
            noisy = noisy.mean(axis=1)
        if sr1 != self.sr:
            g = np.gcd(sr1, self.sr)
            clean = resample_poly(clean, self.sr // g, sr1 // g).astype(np.float32)
        if sr2 != self.sr:
            g = np.gcd(sr2, self.sr)
            noisy = resample_poly(noisy, self.sr // g, sr2 // g).astype(np.float32)
        n = min(len(clean), len(noisy))
        return torch.from_numpy(noisy[:n].copy()), torch.from_numpy(clean[:n].copy()), clean_path.name
