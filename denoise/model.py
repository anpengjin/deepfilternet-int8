"""轻量膨胀卷积残差网络：输入归一化 log-magnitude，输出 [0,1] 掩码。"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .lsq import LSQAct, LSQWeight


class QConv2d(nn.Module):
    def __init__(self, cin, cout, k=3, dilation=(1, 1), relu=False):
        super().__init__()
        pad = ((k - 1) // 2 * dilation[0], (k - 1) // 2 * dilation[1])
        self.conv = nn.Conv2d(cin, cout, k, padding=pad, dilation=dilation, bias=True)
        self.wq = LSQWeight(cout)
        self.aq = LSQAct()
        self.relu = relu

    def forward(self, x):
        w = self.wq(self.conv.weight)
        y = F.conv2d(x, w, self.conv.bias, padding=self.conv.padding,
                     dilation=self.conv.dilation)
        if self.relu:
            y = F.relu(y)
        return self.aq(y)


class ResBlock(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        # 频率方向不做膨胀，时间方向膨胀 d，扩大时域感受野
        self.conv1 = QConv2d(c, c, 3, dilation=(1, d), relu=True)
        self.conv2 = QConv2d(c, c, 3, dilation=(1, d), relu=False)
        self.aq_out = LSQAct()

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        y = y + x
        y = F.relu(y)
        return self.aq_out(y)


class Denoiser(nn.Module):
    def __init__(self, channels=32, dilations=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.input_q = LSQAct()
        self.conv_in = QConv2d(1, channels, 3, relu=True)
        self.blocks = nn.ModuleList([ResBlock(channels, d) for d in dilations])
        self.conv_out = QConv2d(channels, 1, 1, relu=False)

    def forward(self, x):
        x = self.input_q(x)
        h = self.conv_in(x)
        for b in self.blocks:
            h = b(h)
        logits = self.conv_out(h)
        return torch.sigmoid(logits)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def set_quant_mode(model, mode):
    for m in model.modules():
        if hasattr(m, "mode"):
            m.mode = mode


def act_quantizers(model):
    for m in model.modules():
        if isinstance(m, LSQAct):
            yield m


@torch.no_grad()
def calibrate(model, batches, device, cfg, norm_mean, norm_std):
    """batches: iterable of noisy waveforms [B, L]; 统计激活范围并初始化 LSQ scale。"""
    from .dsp import stft

    set_quant_mode(model, "calib")
    for q in act_quantizers(model):
        q.reset_calib()
    model.eval()
    for noisy in batches:
        spec = stft(noisy.to(device), cfg)
        x = (torch.log1p(spec.abs()) - norm_mean) / norm_std
        model(x.unsqueeze(1))
    for q in act_quantizers(model):
        q.apply_calib()
    for m in model.modules():
        if isinstance(m, QConv2d):
            m.wq.init_from_weight(m.conv.weight)
    set_quant_mode(model, "none")
