"""DeepFilterNet int8 参数提取、二进制打包与 Python 整数参考推理。

本模块是「Python 训练结果」与「C int8 推理」之间的唯一契约：
  * build_pack 从 QAT 模型提取 per-tensor 权重、各层 scale 与 LUT；
  * write_bin 按 v2 格式写出参数包（C 端 audio_ainr_model.c 按同一顺序读取）；
  * int8_forward 用 numpy 复刻 C 端整数推理，用于交叉验证。

所有量化点均与 C 端保持一致：int32 累加 -> float32 requant -> 四舍六入
（round-half-to-even，对应 C 的 lrintf）。
"""
import struct
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

from .dfn_qat import QMAX, build_lut

MAGIC = 0x324E4644  # 'DFN2'
VERSION = 2

ACT_ID = {"identity": 0, "elu": 1, "relu": 2, "sigmoid": 3, "tanh": 4}


def _clamp_i8(v):
    return np.clip(np.rint(v), -QMAX, QMAX).astype(np.int8)


@dataclass
class ConvPack:
    cout: int
    cin: int
    kh: int
    kw: int
    pad_h: int
    pad_w: int
    stride_h: int
    stride_w: int
    up: int
    act_lut: int
    sw: float
    s_in: float
    s_q: float
    s_out: float
    w: np.ndarray
    bias: np.ndarray
    lut: np.ndarray


@dataclass
class GRUPack:
    cin: int
    hidden: int
    lut_sig: int
    lut_tanh: int
    sw_zr: float
    sw_n: float
    s_g: float
    s_zr: float
    s_gate: float
    s_npre: float
    s_n: float
    wzr: np.ndarray
    bzr: np.ndarray
    wn: np.ndarray
    bn: np.ndarray


@dataclass
class DFPack:
    cout: int
    cin: int
    sw: float
    s_in: float
    s_out: float
    w: np.ndarray
    bias: np.ndarray


@dataclass
class Pack:
    convs: List[ConvPack]
    gru: List[GRUPack]
    df: DFPack
    luts: List[tuple]
    M: np.ndarray
    col: np.ndarray
    norm_mean: float
    norm_std: float
    in_scale: float
    mask_scale: float
    df_scale: float
    s_g: float
    erb_eps: float
    bands: int
    df_order: int
    df_bins: int
    groups: int
    hidden: int
    n_fft: int
    hop: int
    n_freq: int
    max_frames: int


def _f(t):
    return float(t.detach().abs().clamp(min=1e-8).cpu())


def _wq(w, sw):
    return np.clip(np.rint(w / sw), -QMAX, QMAX).astype(np.int8)


def collect_luts(model):
    luts = []
    conv_lut = []
    for blk in model.conv_modules():
        act, sq, so = blk.lut_spec()
        conv_lut.append(len(luts))
        luts.append((ACT_ID[act], sq, so, build_lut(act, sq, so)))
    gru_lut = []
    for cell in model.gru_cells_ordered():
        sig, tanh = cell.lut_specs()
        isig = len(luts)
        luts.append((ACT_ID[sig[0]], sig[1], sig[2], build_lut(sig[0], sig[1], sig[2])))
        itanh = len(luts)
        luts.append((ACT_ID[tanh[0]], tanh[1], tanh[2], build_lut(tanh[0], tanh[1], tanh[2])))
        gru_lut.append((isig, itanh))
    return luts, conv_lut, gru_lut


def build_pack(model, M, col, mean, std, n_fft, hop, max_frames=0):
    model.eval()
    luts, conv_lut, gru_lut = collect_luts(model)
    s_g = _f(model.gru.gq.scale)
    in_scale = _f(model.input_q.scale)

    convs = []
    s_in = in_scale
    for i, blk in enumerate(model.conv_modules()):
        if i == 3:  # 解码器第一层直接接收 GRU 输出（s_g）
            s_in = s_g
        conv = blk.conv
        w = conv.weight.detach().cpu().numpy()
        sw = _f(blk.wq.scale)
        b = conv.bias.detach().cpu().numpy()
        sq = _f(blk.aq_pre.scale)
        so = _f(blk.aq_out.scale)
        cp = ConvPack(
            cout=conv.out_channels, cin=conv.in_channels,
            kh=conv.kernel_size[0], kw=conv.kernel_size[1],
            pad_h=conv.padding[0], pad_w=conv.padding[1],
            stride_h=conv.stride[0], stride_w=conv.stride[1],
            up=int(blk.up), act_lut=conv_lut[i],
            sw=sw, s_in=s_in, s_q=sq, s_out=so,
            w=_wq(w, sw),
            bias=np.rint(b / (sw * s_in)).astype(np.int32),
            lut=luts[conv_lut[i]][3],
        )
        convs.append(cp)
        s_in = so

    gru = []
    for (cell, (isig, itanh)) in zip(model.gru_cells_ordered(), gru_lut):
        wzr = cell.lin_zr.weight.detach().cpu().numpy()
        wn = cell.lin_n.weight.detach().cpu().numpy()
        sw_zr = _f(cell.wq_zr.scale)
        sw_n = _f(cell.wq_n.scale)
        gru.append(GRUPack(
            cin=cell.cin, hidden=cell.hidden, lut_sig=isig, lut_tanh=itanh,
            sw_zr=sw_zr, sw_n=sw_n, s_g=s_g,
            s_zr=_f(cell.pq_zr.scale), s_gate=_f(cell.gate_q.scale),
            s_npre=_f(cell.pq_n.scale), s_n=_f(cell.n_q.scale),
            wzr=_wq(wzr, sw_zr),
            bzr=np.rint(cell.lin_zr.bias.detach().cpu().numpy() / (sw_zr * s_g)).astype(np.int32),
            wn=_wq(wn, sw_n),
            bn=np.rint(cell.lin_n.bias.detach().cpu().numpy() / (sw_n * s_g)).astype(np.int32),
        ))

    dfl = model.df_head
    sw = _f(dfl.wq.scale)
    dfp = DFPack(
        cout=dfl.linear.out_features, cin=dfl.linear.in_features,
        sw=sw, s_in=s_g, s_out=_f(dfl.aq_out.scale),
        w=_wq(dfl.linear.weight.detach().cpu().numpy(), sw),
        bias=np.rint(dfl.linear.bias.detach().cpu().numpy() / (sw * s_g)).astype(np.int32),
    )

    return Pack(
        convs=convs, gru=gru, df=dfp, luts=luts,
        M=np.asarray(M, dtype=np.float32), col=np.asarray(col, dtype=np.float32),
        norm_mean=float(mean), norm_std=float(std),
        in_scale=in_scale, mask_scale=_f(model.mask_head.aq_out.scale),
        df_scale=_f(dfl.aq_out.scale), s_g=s_g, erb_eps=1e-5,
        bands=model.bands, df_order=model.df_order, df_bins=model.df_bins,
        groups=model.groups, hidden=model.hidden,
        n_fft=n_fft, hop=hop, n_freq=n_fft // 2 + 1, max_frames=max_frames,
    )


def write_bin(path, pack: Pack):
    with open(path, "wb") as f:
        f.write(struct.pack("<Ii", MAGIC, VERSION))
        f.write(struct.pack("<12i", len(pack.convs), len(pack.gru), pack.groups,
                            pack.hidden, pack.bands, pack.df_order, pack.df_bins,
                            pack.n_fft, pack.hop, pack.n_freq, pack.max_frames,
                            len(pack.luts)))
        f.write(struct.pack("<6f", pack.norm_mean, pack.norm_std, pack.in_scale,
                            pack.mask_scale, pack.df_scale, pack.erb_eps))
        f.write(pack.M.astype(np.float32).tobytes())
        f.write(pack.col.astype(np.float32).tobytes())
        for act, sq, so, lut in pack.luts:
            f.write(struct.pack("<iff", act, sq, so))
            f.write(lut.astype(np.int8).tobytes())
        for L in pack.convs:
            f.write(struct.pack("<10i", L.cout, L.cin, L.kh, L.kw, L.pad_h, L.pad_w,
                                L.stride_h, L.stride_w, L.up, L.act_lut))
            f.write(struct.pack("<4f", L.sw, L.s_in, L.s_q, L.s_out))
            f.write(L.w.astype(np.int8).tobytes())
            f.write(L.bias.astype(np.int32).tobytes())
        for G in pack.gru:
            f.write(struct.pack("<4i", G.cin, G.hidden, G.lut_sig, G.lut_tanh))
            f.write(struct.pack("<7f", G.sw_zr, G.sw_n, G.s_g, G.s_zr, G.s_gate,
                                G.s_npre, G.s_n))
            f.write(G.wzr.astype(np.int8).tobytes())
            f.write(G.bzr.astype(np.int32).tobytes())
            f.write(G.wn.astype(np.int8).tobytes())
            f.write(G.bn.astype(np.int32).tobytes())
        D = pack.df
        f.write(struct.pack("<2i", D.cout, D.cin))
        f.write(struct.pack("<3f", D.sw, D.s_in, D.s_out))
        f.write(D.w.astype(np.int8).tobytes())
        f.write(D.bias.astype(np.int32).tobytes())


# ---------------- 整数参考推理（与 C 端逐层对应） ----------------

def _conv2d(x, L: ConvPack):
    xt = torch.from_numpy(x.astype(np.float64))
    if L.up:
        xt = xt.repeat_interleave(2, dim=1)
    w = torch.from_numpy(L.w.astype(np.float64))
    b = torch.from_numpy(L.bias.astype(np.float64))
    y = F.conv2d(xt.unsqueeze(0), w, b, stride=(L.stride_h, L.stride_w),
                 padding=(L.pad_h, L.pad_w))[0]
    mult = np.float32(L.sw * L.s_in / L.s_q)
    q = torch.clamp(torch.round(y.to(torch.float32) * float(mult)), -QMAX, QMAX)
    q = q.to(torch.int64).numpy().astype(np.int16) + 128
    return L.lut[q]


def _gru_cell(x, h, G: GRUPack, luts):
    cin = G.cin
    cat = np.concatenate([x.astype(np.int8), h.astype(np.int8)]).astype(np.float64)
    acc = G.bzr.astype(np.float64).reshape(-1, 1) + G.wzr.astype(np.float64) @ cat.reshape(-1, 1)
    mult = np.float32(G.sw_zr * G.s_g / G.s_zr)
    pre = np.clip(np.rint(acc[:, 0].astype(np.float32) * mult), -QMAX, QMAX).astype(np.int16) + 128
    zr = luts[G.lut_sig][3][pre]
    z, r = zr[:G.hidden], zr[G.hidden:]

    rh = np.clip(np.rint(r.astype(np.float32) * h.astype(np.float32) * np.float32(G.s_gate)),
                 -QMAX, QMAX).astype(np.int8)

    cat2 = np.concatenate([x.astype(np.int8), rh]).astype(np.float64)
    acc = G.bn.astype(np.float64).reshape(-1, 1) + G.wn.astype(np.float64) @ cat2.reshape(-1, 1)
    mult = np.float32(G.sw_n * G.s_g / G.s_npre)
    pre = np.clip(np.rint(acc[:, 0].astype(np.float32) * mult), -QMAX, QMAX).astype(np.int16) + 128
    n = luts[G.lut_tanh][3][pre]

    n_scale = np.float32(G.s_n / G.s_g)
    zg = z.astype(np.float32) * np.float32(G.s_gate)
    v = (np.float32(1.0) - zg) * (n.astype(np.float32) * n_scale) + zg * h.astype(np.float32)
    return np.clip(np.rint(v), -QMAX, QMAX).astype(np.int8)


def int8_forward(pack: Pack, spec_re, spec_im):
    """spec_re/im: [F,T] float32 -> 增强后的复数谱 [F,T] complex64。"""
    Fn, T = spec_re.shape
    mag = np.sqrt(spec_re.astype(np.float32) ** 2 + spec_im.astype(np.float32) ** 2)
    erb = pack.M.astype(np.float32) @ mag  # [bands,T]
    feat = (np.log(erb + pack.erb_eps) - pack.norm_mean) / pack.norm_std
    xq = np.clip(np.rint(feat / pack.in_scale), -QMAX, QMAX).astype(np.int8)[None]

    h = xq
    for L in pack.convs[:3]:
        h = _conv2d(h, L)
    s_enc = pack.convs[2].s_out
    hq = np.clip(np.rint(h.astype(np.float32) * np.float32(s_enc / pack.s_g)),
                 -QMAX, QMAX).astype(np.int8)

    C, H, Tt = hq.shape
    cpg = C // pack.groups
    xs = [hq[g * cpg:(g + 1) * cpg].reshape(cpg * H, Tt) for g in range(pack.groups)]

    states = [[np.zeros(pack.hidden, np.int8) for _ in range(pack.groups)]
              for _ in range(3)]
    v = np.zeros((pack.groups * pack.hidden, Tt), np.int8)
    nl = len(pack.gru) // pack.groups
    for t in range(Tt):
        inp = [xs[g][:, t].copy() for g in range(pack.groups)]
        for l in range(nl):
            nxt = []
            for g in range(pack.groups):
                hh = _gru_cell(inp[g], states[l][g], pack.gru[l * pack.groups + g], pack.luts)
                states[l][g] = hh
                nxt.append(hh)
            inp = nxt
        v[:, t] = np.concatenate(inp)

    d = np.zeros((64, 4, Tt), np.int8)
    for c in range(64):
        for q in range(4):
            d[c, q, :] = v[c * 4 + q, :]
    for L in pack.convs[3:6]:
        d = _conv2d(d, L)
    mask = _conv2d(d, pack.convs[6])[0]  # [bands,T] int8
    mask_erb = mask.astype(np.float32) * np.float32(pack.mask_scale)

    D = pack.df
    acc = D.bias.astype(np.float64).reshape(-1, 1) + D.w.astype(np.float64) @ v.astype(np.float64)
    mult = np.float32(D.sw * D.s_in / D.s_out)
    dfq = np.clip(np.rint(acc.astype(np.float32) * mult), -QMAX, QMAX).astype(np.int8)
    dfc = dfq.astype(np.float32) * np.float32(D.s_out)  # [cout,T]

    mask_lin = (pack.M.T @ mask_erb) / np.maximum(pack.col, 1e-8)[:, None]
    coef = dfc.reshape(pack.df_order, pack.df_bins, 2, Tt)
    coef_c = coef[:, :, 0, :] + 1j * coef[:, :, 1, :]

    X = spec_re.astype(np.float32) + 1j * spec_im.astype(np.float32)
    xlow = X[:pack.df_bins, :]
    ylow = np.zeros((pack.df_bins, Tt), np.complex64)
    for i in range(pack.df_order):
        if i == 0:
            xs_i = xlow
        else:
            xs_i = np.concatenate([np.zeros((pack.df_bins, i), np.complex64),
                                   xlow[:, :-i]], axis=1)
        ylow = ylow + coef_c[i] * xs_i
    Y = np.zeros((Fn, Tt), np.complex64)
    Y[:pack.df_bins, :] = ylow
    Y[pack.df_bins:, :] = mask_lin[pack.df_bins:, :] * X[pack.df_bins:, :]
    Y[0, :] = Y[0, :].real
    Y[Fn - 1, :] = Y[Fn - 1, :].real
    return Y
