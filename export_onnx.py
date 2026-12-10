"""导出 int8 ONNX（QLinearConv/QDQ）与 C 端 int8 参数包，并用 onnxruntime 校验数值一致性。"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

from denoise.config import AudioCfg, C_DIR, ModelCfg, WORK_DIR
from denoise.dsp import stft
from denoise.model import Denoiser, set_quant_mode

MAGIC = 0x314E4441  # 'ADN1'
VERSION = 1


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default=str(WORK_DIR / "run" / "best_qat.pt"))
    p.add_argument("--out-dir", type=str, default=str(WORK_DIR))
    p.add_argument("--c-out", type=str, default=str(C_DIR / "model"))
    p.add_argument("--verify-items", type=int, default=4)
    return p.parse_args()


def to_np(t):
    return t.detach().cpu().numpy()


class Layer:
    """一个 int8 卷积层的导出参数。"""

    def __init__(self, conv, s_in):
        w = to_np(conv.conv.weight)                     # [M,C,kh,kw]
        m = w.shape[0]
        sw = to_np(conv.wq.scale.abs().clamp(min=1e-8))  # [M]
        sw = np.maximum(sw, 1e-8)
        wq = np.clip(np.rint(w / sw.reshape(-1, 1, 1, 1)), -127, 127).astype(np.int8)
        s_out = float(conv.aq.scale.detach().abs().clamp(min=1e-6).cpu())
        b = to_np(conv.conv.bias)
        bq = np.rint(b / (sw * s_in)).astype(np.int32)
        mult = (sw * s_in / s_out).astype(np.float32)
        self.w = wq
        self.bias = bq
        self.wscale = sw.astype(np.float32)
        self.mult = mult
        self.s_in = float(s_in)
        self.s_out = float(s_out)
        self.m, self.c, self.kh, self.kw = wq.shape
        self.pad_h, self.pad_w = conv.conv.padding
        self.dil_h, self.dil_w = conv.conv.dilation
        self.relu = bool(conv.relu)


def build_graph(model, audio: AudioCfg):
    nodes, inits = [], []
    name = [0]

    def uid(prefix):
        name[0] += 1
        return f"{prefix}_{name[0]}"

    def init(name_, arr):
        inits.append(numpy_helper.from_array(arr, name_))
        return name_

    def const_f32(v, name_=None):
        return init(name_ or uid("s"), np.array(v, dtype=np.float32))

    zp_i8 = init("zp_i8", np.array(0, dtype=np.int8))
    clip_min = init("clip_min", np.array(0, dtype=np.int8))
    clip_max = init("clip_max", np.array(127, dtype=np.int8))

    in_scale = float(model.input_q.scale.detach().abs().clamp(min=1e-6).cpu())
    out_scale = float(model.conv_out.aq.scale.detach().abs().clamp(min=1e-6).cpu())

    x = "input"
    s_cur = in_scale
    nodes.append(helper.make_node(
        "QuantizeLinear", [x, const_f32(in_scale, "in_scale"), zp_i8], ["xq"]))

    def emit_conv(x_name, layer: Layer, relu):
        i = name[0] + 1
        name[0] += 1
        w_name = init(f"w_{i}", layer.w)
        ws_name = init(f"ws_{i}", layer.wscale)
        b_name = init(f"b_{i}", layer.bias)
        y_scale = const_f32(layer.s_out, f"ys_{i}")
        y = f"y_{i}"
        nodes.append(helper.make_node(
            "QLinearConv",
            [x_name, const_f32(layer.s_in), zp_i8, w_name, ws_name, zp_i8,
             y_scale, zp_i8, b_name],
            [y], pads=[layer.pad_h, layer.pad_w, layer.pad_h, layer.pad_w],
            dilations=[layer.dil_h, layer.dil_w]))
        if not relu:
            return y
        yr = f"yr_{i}"
        nodes.append(helper.make_node("Clip", [y, clip_min, clip_max], [yr]))
        return yr

    def emit_add(x_skip, y_conv, s_skip, s_conv, s_out):
        i = name[0] + 1
        name[0] += 1
        dq1 = f"dq1_{i}"
        dq2 = f"dq2_{i}"
        nodes.append(helper.make_node(
            "DequantizeLinear", [y_conv, const_f32(s_conv), zp_i8], [dq1]))
        nodes.append(helper.make_node(
            "DequantizeLinear", [x_skip, const_f32(s_skip), zp_i8], [dq2]))
        add = f"add_{i}"
        nodes.append(helper.make_node("Add", [dq1, dq2], [add]))
        q = f"addq_{i}"
        nodes.append(helper.make_node(
            "QuantizeLinear", [add, const_f32(s_out, f"aos_{i}"), zp_i8], [q]))
        qr = f"addr_{i}"
        nodes.append(helper.make_node("Clip", [q, clip_min, clip_max], [qr]))
        return qr

    layers = []
    conv_in = Layer(model.conv_in, in_scale)
    layers.append(("conv", conv_in, True))
    h = emit_conv("xq", conv_in, True)
    s_cur = conv_in.s_out

    for blk in model.blocks:
        c1 = Layer(blk.conv1, s_cur)
        c2 = Layer(blk.conv2, c1.s_out)
        s_out = float(blk.aq_out.scale.detach().abs().clamp(min=1e-6).cpu())
        layers.append(("conv", c1, True))
        layers.append(("conv", c2, False))
        layers.append(("add", (s_cur, c2.s_out, s_out)))
        t = emit_conv(h, c1, True)
        u = emit_conv(t, c2, False)
        h = emit_add(h, u, s_cur, c2.s_out, s_out)
        s_cur = s_out

    conv_out = Layer(model.conv_out, s_cur)
    layers.append(("conv", conv_out, False))
    logits = emit_conv(h, conv_out, False)
    nodes.append(helper.make_node(
        "DequantizeLinear", [logits, const_f32(out_scale, "out_scale"), zp_i8], ["logits_f"]))
    nodes.append(helper.make_node("Sigmoid", ["logits_f"], ["mask"]))

    graph = helper.make_graph(
        nodes, "denoise_int8",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, audio.n_freq, "T"])],
        [helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, audio.n_freq, "T"])],
        inits)
    model_onnx = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model_onnx.ir_version = 8
    return model_onnx, layers, in_scale, out_scale, conv_in


def write_bin(path, layers, in_scale, out_scale, audio, norm_mean, norm_std):
    path.parent.mkdir(parents=True, exist_ok=True)
    convs = [x for x in layers if x[0] == "conv"]
    adds = [x for x in layers if x[0] == "add"]
    channels = convs[0][1].m
    with open(path, "wb") as f:
        f.write(struct.pack("<Iiiii", MAGIC, VERSION, len(convs), len(adds), channels))
        f.write(struct.pack("<iii", audio.n_fft, audio.hop, audio.n_freq))
        f.write(struct.pack("<ff", norm_mean, norm_std))
        f.write(struct.pack("<ff", in_scale, out_scale))
        # 按 conv_in, (block: conv1 conv2 add)*, conv_out 的顺序写
        ai = 0
        for kind, obj, *rest in layers:
            if kind == "conv":
                L: Layer = obj
                f.write(struct.pack("<9i", L.m, L.c, L.kh, L.kw, L.pad_h, L.pad_w,
                                    L.dil_h, L.dil_w, 1 if L.relu else 0))
                f.write(struct.pack("<ff", L.s_in, L.s_out))
                f.write(L.w.astype(np.int8).tobytes())
                f.write(L.bias.astype(np.int32).tobytes())
                f.write(L.wscale.astype(np.float32).tobytes())
                f.write(L.mult.astype(np.float32).tobytes())
            else:
                s_skip, s_conv, s_out = obj
                f.write(struct.pack("<ff", float(s_conv / s_out), float(s_skip / s_out)))
                ai += 1
    return path


def verify(onnx_path, model, audio, mean, std, items):
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    set_quant_mode(model, "qat")
    model.eval()
    diffs = []
    with torch.no_grad():
        for noisy, _ in items:
            spec = stft(noisy.unsqueeze(0), audio)
            x = ((torch.log1p(spec.abs()) - mean) / std).unsqueeze(1)
            m_t = model(x).squeeze().cpu().numpy()
            m_o = sess.run(None, {"input": x.numpy()})[0].squeeze()
            d = np.abs(m_t - m_o)
            diffs.append((float(d.max()), float(d.mean()),
                          float(np.corrcoef(m_t.ravel(), m_o.ravel())[0, 1])))
    return diffs


def main():
    args = parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu")
    audio = AudioCfg(**ckpt["audio"])
    mc = ckpt["model_cfg"]
    model = Denoiser(channels=mc["channels"], dilations=tuple(mc["dilations"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    mean, std = float(ckpt["norm_mean"]), float(ckpt["norm_std"])
    print(f"ckpt stage={ckpt['stage']} val_sisdr={ckpt['val_sisdr']:.3f} dB")

    onnx_model, layers, in_scale, out_scale, conv_in = build_graph(model, audio)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "denoise_int8.onnx"
    onnx.save(onnx_model, onnx_path)
    print(f"saved {onnx_path}  ({onnx_path.stat().st_size/1024:.1f} KB)")

    # 数值校验用真实测试音频
    from denoise.data import PairedEvalWavs
    ds = PairedEvalWavs("test", sr=audio.sr)
    items = [ds[i][:2] for i in range(args.verify_items)]
    diffs = verify(onnx_path, model, audio, torch.tensor(mean), torch.tensor(std), items)
    print("onnxruntime vs torch-QAT mask diff (max/mean/corr):")
    for d in diffs:
        print(f"  {d[0]:.5f}  {d[1]:.6f}  {d[2]:.6f}")

    # C 参数包
    c_bin = Path(args.c_out) / "model_int8.bin"
    write_bin(c_bin, layers, in_scale, out_scale, audio, mean, std)
    print(f"saved {c_bin} ({c_bin.stat().st_size/1024:.1f} KB)")

    meta = {
        "audio": audio.to_dict(), "model": mc,
        "norm_mean": mean, "norm_std": std,
        "in_scale": in_scale, "out_scale": out_scale,
        "n_layers": sum(1 for x in layers if x[0] == "conv"),
        "n_blocks": sum(1 for x in layers if x[0] == "add"),
        "conv_shapes": [[x[1].m, x[1].c, x[1].kh, x[1].kw] for x in layers if x[0] == "conv"],
    }
    with open(out_dir / "model_int8_meta.json", "w", encoding="utf8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: meta[k] for k in ("n_layers", "n_blocks", "in_scale", "out_scale")}, indent=2))


if __name__ == "__main__":
    main()
