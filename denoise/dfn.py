"""DeepFilterNet（ERB + 分组 GRU + 5 阶深度滤波）的 PyTorch 实现。

网络结构（16 kHz, n_fft=512, hop=256, F=257）：
  输入   log-ERB 特征 [1, 32, T]
  编码器 32 -> 16 -> 8 -> 4（频率方向 stride 2），通道 32/64/128
  分组GRU 2 组 × 2 层，每组输入 64ch×4freq=256，hidden=128
  解码器 4 -> 8 -> 16 -> 32（频率方向上采样），通道 64/64/32
  mask 头 32 -> 1（sigmoid）→ mask_erb[32, T]
  DF 头   256 -> 2*5*96（identity）→ 每帧 5 阶 × 96 bin 复数系数
"""
import torch
import torch.nn as nn

from .dfn_qat import AQuant, ConvBlock, GroupedGRU, LinearBlock, set_quant_mode
from .dsp import stft

BANDS = 32
DF_ORDER = 5
DF_BINS = 96
GRU_GROUPS = 2
GRU_HIDDEN = 128


class DFNet(nn.Module):
    def __init__(self, bands=BANDS, df_order=DF_ORDER, df_bins=DF_BINS,
                 groups=GRU_GROUPS, hidden=GRU_HIDDEN):
        super().__init__()
        self.bands = bands
        self.df_order = df_order
        self.df_bins = df_bins
        self.groups = groups
        self.hidden = hidden

        self.input_q = AQuant()
        self.enc1 = ConvBlock(1, 32, k=3, stride=(2, 1), act="elu")
        self.enc2 = ConvBlock(32, 64, k=3, stride=(2, 1), act="elu")
        self.enc3 = ConvBlock(64, 128, k=3, stride=(2, 1), act="elu")
        # 每组 64 通道 × 4 频点 = 256 维输入
        self.gru = GroupedGRU(groups=groups, layers=2,
                              cin_per_group=(128 // groups) * 4, hidden=hidden)
        self.dec1 = ConvBlock(64, 64, k=3, up=1, act="elu")
        self.dec2 = ConvBlock(64, 32, k=3, up=1, act="elu")
        self.dec3 = ConvBlock(32, 32, k=3, up=1, act="elu")
        self.mask_head = ConvBlock(32, 1, k=1, act="sigmoid")
        self.df_head = LinearBlock(groups * hidden, 2 * df_order * df_bins, act="identity")

    def conv_modules(self):
        """按 C 端加载顺序返回卷积模块。"""
        return [self.enc1, self.enc2, self.enc3, self.dec1, self.dec2, self.dec3,
                self.mask_head]

    def gru_cells_ordered(self):
        return list(self.gru.cells_ordered())

    def forward(self, x):
        """x: [B, 1, bands, T] 归一化 ERB 特征。返回 (mask_erb [B,bands,T], dfc [B,T,2*I*B])。"""
        B = x.shape[0]
        T = x.shape[-1]
        h = self.input_q(x)
        h = self.enc1(h)
        h = self.enc2(h)
        h = self.enc3(h)                      # [B,128,4,T]
        cpg = h.shape[1] // self.groups
        enc_f = h.shape[2]
        xs = [h[:, g * cpg:(g + 1) * cpg, :, :].reshape(B, cpg * enc_f, T)
              for g in range(self.groups)]
        v = self.gru(xs)                      # [B, groups*hidden, T]

        dc = h.shape[1] // self.groups
        d = v.transpose(1, 2).reshape(B, T, dc, enc_f).permute(0, 2, 3, 1)  # [B,dc,enc_f,T]
        d = self.dec1(d)
        d = self.dec2(d)
        d = self.dec3(d)                      # [B,32,32,T]
        mask_erb = self.mask_head(d).squeeze(1)  # [B,32,T]
        dfc = self.df_head(v.transpose(1, 2))    # [B,T,2*I*B]
        return mask_erb, dfc

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def set_mode(self, mode):
        set_quant_mode(self, mode)


def erb_features(mag, M, mean, std, eps=1e-5):
    """mag [B,F,T] -> 归一化 ERB 特征 [B,1,bands,T]。"""
    erb = torch.einsum("ef,bft->bet", M, mag)
    return ((torch.log(erb + eps) - mean) / std).unsqueeze(1)


@torch.no_grad()
def erb_stats(wavs, cfg, M, eps=1e-5, max_items=200):
    vals = []
    for w in wavs[:max_items]:
        mag = stft(w.unsqueeze(0), cfg).abs()
        erb = torch.einsum("ef,bft->bet", M, mag)
        vals.append(torch.log(erb + eps).flatten())
    v = torch.cat(vals)
    return float(v.mean()), float(v.std())


def mask_lin_from_erb(mask_erb, M, col, eps=1e-8):
    """mask_erb [B,bands,T] -> 线性频点 mask [B,F,T]。"""
    up = torch.einsum("ef,bet->bft", M, mask_erb)
    return up / col.clamp_min(eps).view(1, -1, 1)


def apply_df(spec, mask_erb, dfc, M, col, df_order=DF_ORDER, df_bins=DF_BINS):
    """复数深度滤波。

    spec: [B,F,T] complex；mask_erb: [B,bands,T]；dfc: [B,T,2*order*bins]。
    低频 [0,bins) 用 order 阶复数滤波，其余频点用 ERB 上采样的实 mask。
    """
    B, F, T = spec.shape
    mask_lin = mask_lin_from_erb(mask_erb, M, col)
    coef = dfc.view(B, T, df_order, df_bins, 2)
    coef_c = torch.complex(coef[..., 0], coef[..., 1])  # [B,T,order,bins]

    y = torch.zeros_like(spec)
    xlow = spec[:, :df_bins, :]
    for i in range(df_order):
        if i == 0:
            xs = xlow
        else:
            pad = torch.zeros(B, df_bins, i, dtype=spec.dtype, device=spec.device)
            xs = torch.cat([pad, xlow[:, :, :-i]], dim=-1)
        c = coef_c[:, :, i, :].transpose(1, 2)  # [B,bins,T]
        y[:, :df_bins, :] = y[:, :df_bins, :] + c * xs
    y[:, df_bins:, :] = mask_lin[:, df_bins:, :] * spec[:, df_bins:, :]

    yr = torch.view_as_real(y)
    yr[:, 0, :, 1] = 0.0
    yr[:, F - 1, :, 1] = 0.0
    return torch.view_as_complex(yr.contiguous())


def enhance(model, spec, M, col, mean, std):
    """spec [B,F,T] complex -> 增强后复数谱。"""
    feat = erb_features(spec.abs(), M, mean, std)
    mask_erb, dfc = model(feat)
    return apply_df(spec, mask_erb, dfc, M, col, model.df_order, model.df_bins)
