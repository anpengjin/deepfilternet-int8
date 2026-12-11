from dataclasses import dataclass, asdict
from pathlib import Path

DATA_ROOT = Path(r"D:\learning\Anpj\100_data\Demand\DS_10283_2791")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = PROJECT_ROOT / "work"
C_DIR = PROJECT_ROOT / "c"


@dataclass
class AudioCfg:
    sr: int = 16000
    n_fft: int = 512
    hop: int = 160  # 10 ms 帧移，流式推理粒度
    win: int = 512
    crop_sec: float = 2.0

    @property
    def n_freq(self) -> int:
        return self.n_fft // 2 + 1

    def to_dict(self):
        return asdict(self)


@dataclass
class ModelCfg:
    channels: int = 32
    dilations: tuple = (1, 2, 4, 8, 16, 32)

    def to_dict(self):
        return {"channels": self.channels, "dilations": list(self.dilations)}
