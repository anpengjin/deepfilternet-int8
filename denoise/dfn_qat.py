"""DeepFilterNet 的量化感知训练组件。

量化约定（与导出/C 端严格对应）：
  * 权重：per-tensor 对称 int8，scale 由权重统计初始化，QAT 中通过 STE 伪量化并冻结；
  * 激活：per-tensor 对称 int8，scale 由校准确定，QAT 中冻结；
  * 激活函数（ELU / ReLU / sigmoid / tanh）在 C 端用 256 项 int8 LUT 实现，
    LUT 由「激活前 scale s_q」和「激活后 scale s_out」在导出时生成；
  * BN 在 QAT 之前折叠进卷积；
  * GRU 拆成 zr 线性 + sigmoid、n 线性 + tanh，以及逐元素组合几步，
    线性与激活分别量化。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QMAX = 127


class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def qround(x):
    return _RoundSTE.apply(x)


class WQuant(nn.Module):
    """per-tensor 对称 int8 权重量化。"""

    def __init__(self, qmax=QMAX):
        super().__init__()
        self.qmax = qmax
        self.mode = "none"
        self.scale = nn.Parameter(torch.tensor(1.0))

    @torch.no_grad()
    def init_from_weight(self, w):
        s = 2.0 * w.detach().abs().mean() / (self.qmax ** 0.5)
        self.scale.fill_(float(s.clamp(min=1e-5)))

    def forward(self, w):
        if self.mode != "qat":
            return w
        s = self.scale.abs().clamp(min=1e-8)
        q = torch.clamp(qround(w / s), -self.qmax, self.qmax)
        return w + (q * s - w).detach()


class AQuant(nn.Module):
    """per-tensor 对称 int8 激活量化，带校准缓冲。"""

    def __init__(self, qmax=QMAX):
        super().__init__()
        self.qmax = qmax
        self.mode = "none"
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("calib_max", torch.zeros(1))

    def reset_calib(self):
        self.calib_max.zero_()

    def apply_calib(self):
        s = (self.calib_max / self.qmax).clamp(min=1e-6)
        with torch.no_grad():
            self.scale.fill_(float(s.reshape(())))

    def forward(self, x):
        if self.mode == "calib":
            with torch.no_grad():
                m = x.detach().abs().amax()
                if m > self.calib_max:
                    self.calib_max.fill_(m)
            return x
        if self.mode == "qat":
            s = self.scale.abs().clamp(min=1e-6)
            q = torch.clamp(qround(x / s), -self.qmax, self.qmax)
            return x + (q * s - x).detach()
        return x


def act_apply(name, x):
    if name == "elu":
        return F.elu(x)
    if name == "relu":
        return F.relu(x)
    if name == "sigmoid":
        return torch.sigmoid(x)
    if name == "tanh":
        return torch.tanh(x)
    return x


def build_lut(act, s_in, s_out, alpha=1.0):
    """生成 256 项 int8 查找表：索引为 int8 编码 (q+128)。"""
    codes = np.arange(-128, 128, dtype=np.float64)
    v = codes * float(s_in)
    if act == "elu":
        v = np.where(v > 0, v, alpha * (np.exp(np.minimum(v, 0.0)) - 1.0))
    elif act == "relu":
        v = np.maximum(v, 0.0)
    elif act == "sigmoid":
        v = 1.0 / (1.0 + np.exp(-v))
    elif act == "tanh":
        v = np.tanh(v)
    q = np.clip(np.rint(v / float(s_out)), -QMAX, QMAX)
    return q.astype(np.int8)


class ConvBlock(nn.Module):
    """卷积 + BN + 量化激活。up=1 表示频率方向先最近邻上采样 2 倍再卷积。"""

    def __init__(self, cin, cout, k=3, stride=(1, 1), act="elu", up=0):
        super().__init__()
        pad = (k - 1) // 2
        self.up = up
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=pad, bias=True)
        self.bn = nn.BatchNorm2d(cout)
        self.wq = WQuant()
        self.aq_pre = AQuant()
        self.aq_out = AQuant()
        self.act = act
        self.lut_index = -1

    def forward(self, x):
        if self.up:
            x = F.interpolate(x, scale_factor=(2, 1), mode="nearest")
        w = self.wq(self.conv.weight)
        y = F.conv2d(x, w, self.conv.bias, stride=self.conv.stride, padding=self.conv.padding)
        if self.bn is not None:
            y = self.bn(y)
        y = self.aq_pre(y)
        y = act_apply(self.act, y)
        return self.aq_out(y)

    def fold_bn(self):
        if self.bn is None:
            return
        bn = self.bn
        with torch.no_grad():
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            w = self.conv.weight * scale.reshape(-1, 1, 1, 1)
            b = (self.conv.bias - bn.running_mean) * scale + bn.bias
            self.conv.weight.copy_(w)
            self.conv.bias.copy_(b)
        self.bn = None

    def lut_spec(self):
        return (self.act, float(self.aq_pre.scale.detach().abs().clamp(min=1e-6)),
                float(self.aq_out.scale.detach().abs().clamp(min=1e-6)))


class LinearBlock(nn.Module):
    """逐帧线性层。identity 激活时只做一次输出量化（对应 C 端无 LUT 的线性层）。"""

    def __init__(self, cin, cout, act="identity"):
        super().__init__()
        self.linear = nn.Linear(cin, cout, bias=True)
        self.wq = WQuant()
        self.act = act
        self.aq_out = AQuant()
        if act != "identity":
            self.aq_pre = AQuant()
        else:
            self.aq_pre = None

    def forward(self, x):
        w = self.wq(self.linear.weight)
        y = F.linear(x, w, self.linear.bias)
        if self.aq_pre is not None:
            y = self.aq_pre(y)
            y = act_apply(self.act, y)
        return self.aq_out(y)


class QGRUCell(nn.Module):
    """单组单层 GRU 单元，线性层与激活分别量化。s_g 由外层共享。"""

    def __init__(self, cin, hidden):
        super().__init__()
        self.cin = cin
        self.hidden = hidden
        self.lin_zr = nn.Linear(cin + hidden, 2 * hidden, bias=True)
        self.lin_n = nn.Linear(cin + hidden, hidden, bias=True)
        self.wq_zr = WQuant()
        self.wq_n = WQuant()
        self.pq_zr = AQuant()   # 激活前（s_zr）
        self.gate_q = AQuant()  # sigmoid 后（s_gate）
        self.pq_n = AQuant()    # 激活前（s_npre）
        self.n_q = AQuant()     # tanh 后（s_n）
        self.lut_sig_index = -1
        self.lut_tanh_index = -1

    def forward(self, x, h, gq):
        xq = gq(x)
        hq = gq(h)
        zr = self.wq_zr(self.lin_zr.weight)
        zr = F.linear(torch.cat([xq, hq], dim=-1), zr, self.lin_zr.bias)
        zr = self.pq_zr(zr)
        z, r = torch.chunk(zr, 2, dim=-1)
        z = self.gate_q(torch.sigmoid(z))
        r = self.gate_q(torch.sigmoid(r))

        rh = gq(r * hq)

        wn = self.wq_n(self.lin_n.weight)
        n = F.linear(torch.cat([xq, rh], dim=-1), wn, self.lin_n.bias)
        n = self.pq_n(n)
        n = self.n_q(torch.tanh(n))

        h_new = (1.0 - z) * n + z * hq
        return gq(h_new)

    def lut_specs(self):
        sig = ("sigmoid", float(self.pq_zr.scale.detach().abs().clamp(min=1e-6)),
               float(self.gate_q.scale.detach().abs().clamp(min=1e-6)))
        tanh = ("tanh", float(self.pq_n.scale.detach().abs().clamp(min=1e-6)),
                float(self.n_q.scale.detach().abs().clamp(min=1e-6)))
        return sig, tanh


class GroupedGRU(nn.Module):
    """分组堆叠 GRU：各组独立，所有组/层共享一个全局激活 scale s_g。"""

    def __init__(self, groups=2, layers=2, cin_per_group=256, hidden=128):
        super().__init__()
        self.groups = groups
        self.layers = layers
        self.hidden = hidden
        self.gq = AQuant()
        cells = []
        for l in range(layers):
            cin = cin_per_group if l == 0 else hidden
            cells.append(nn.ModuleList([QGRUCell(cin, hidden) for _ in range(groups)]))
        self.cells = nn.ModuleList(cells)

    def forward(self, xs):
        """xs: list[groups] of [B, cin, T] -> [B, groups*hidden, T]。"""
        B, _, T = xs[0].shape
        states = [[torch.zeros(B, self.hidden, device=xs[0].device, dtype=xs[0].dtype)
                   for _ in range(self.groups)] for _ in range(self.layers)]
        outs = []
        for t in range(T):
            inp = [xs[g][:, :, t] for g in range(self.groups)]
            for l in range(self.layers):
                nxt = []
                for g in range(self.groups):
                    h = self.cells[l][g](inp[g], states[l][g], self.gq)
                    states[l][g] = h
                    nxt.append(h)
                inp = nxt
            outs.append(torch.cat(inp, dim=-1))
        return torch.stack(outs, dim=-1)  # [B, G*hidden, T]

    def cells_ordered(self):
        for l in range(self.layers):
            for g in range(self.groups):
                yield self.cells[l][g]


def set_quant_mode(model, mode):
    for m in model.modules():
        if isinstance(m, (AQuant, WQuant)):
            m.mode = mode


def fold_bn(model):
    for m in model.modules():
        if isinstance(m, ConvBlock):
            m.fold_bn()


def quantizers(model):
    for m in model.modules():
        if isinstance(m, AQuant):
            yield m


def weight_quantizers(model):
    for m in model.modules():
        if isinstance(m, WQuant):
            yield m


@torch.no_grad()
def calibrate(model, feat_batches):
    """feat_batches: 迭代器，产出归一化后的 ERB 特征 [B,1,32,T]。"""
    set_quant_mode(model, "calib")
    for q in quantizers(model):
        q.reset_calib()
    was_training = model.training
    model.eval()
    for x in feat_batches:
        model(x)
    for q in quantizers(model):
        q.apply_calib()

    # 权重量化 scale 由折叠后的权重初始化
    for mod in model.modules():
        if isinstance(mod, ConvBlock):
            mod.wq.init_from_weight(mod.conv.weight)
        elif isinstance(mod, LinearBlock):
            mod.wq.init_from_weight(mod.linear.weight)
        elif isinstance(mod, QGRUCell):
            mod.wq_zr.init_from_weight(mod.lin_zr.weight)
            mod.wq_n.init_from_weight(mod.lin_n.weight)

    set_quant_mode(model, "none")
    if was_training:
        model.train()
