"""LSQ（Learned Step Size Quantization）伪量化模块，导出时使用学习到的 step size。"""
import torch
import torch.nn as nn


class LSQAct(nn.Module):
    """逐 tensor 对称 int8 激活量化，scale 可学习。"""

    def __init__(self, qmax=127):
        super().__init__()
        self.qmax = qmax
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.mode = "none"  # none | calib | qat
        self.register_buffer("calib_max", torch.zeros(1))

    def reset_calib(self):
        self.calib_max.zero_()

    def apply_calib(self):
        s = (self.calib_max / self.qmax).clamp(min=1e-6)
        with torch.no_grad():
            self.scale.copy_(s.reshape(()))

    def forward(self, x):
        if self.mode == "calib":
            with torch.no_grad():
                m = x.detach().abs().amax()
                if m > self.calib_max:
                    self.calib_max.fill_(m)
            return x
        if self.mode == "qat":
            s = self.scale.abs().clamp(min=1e-6)
            q = torch.clamp(torch.round(x / s), -self.qmax, self.qmax)
            # straight-through estimator
            return x + (q * s - x).detach()
        return x


class LSQWeight(nn.Module):
    """逐输出通道对称 int8 权重量化，scale 可学习。"""

    def __init__(self, num_channels, qmax=127):
        super().__init__()
        self.qmax = qmax
        self.scale = nn.Parameter(torch.ones(num_channels))
        self.mode = "none"

    @torch.no_grad()
    def init_from_weight(self, w):
        s = 2.0 * w.detach().abs().mean(dim=(1, 2, 3)) / (self.qmax ** 0.5)
        self.scale.copy_(s.clamp(min=1e-5))

    def forward(self, w):
        if self.mode != "qat":
            return w
        s = self.scale.abs().clamp(min=1e-8).view(-1, 1, 1, 1)
        q = torch.clamp(torch.round(w / s), -self.qmax, self.qmax)
        return w + (q * s - w).detach()
