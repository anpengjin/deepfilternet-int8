"""对比 C 端 int8 推理、Python int8 参考、Python QAT 三者的输出差异。

用法：
  py -3.12 compare_dfn.py
  py -3.12 compare_dfn.py --names p232_001,p232_002,p232_003

产物（默认 work/compare）：
  c/<name>.wav         C 端输出
  py_int8/<name>.wav   Python 整数参考输出
  py_qat/<name>.wav    Python QAT 伪量化输出
  summary.json         全部指标
  summary.md           可直接阅读的对比表
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from denoise.config import AudioCfg, C_DIR, WORK_DIR
from denoise.dfn import DFNet, apply_df, erb_features
from denoise.dfn_qat import fold_bn, set_quant_mode
from denoise.dfn_ref import build_pack, int8_forward, write_bin
from denoise.dsp import istft, si_sdr, stft

DEFAULT_NAMES = "p232_001,p232_002,p232_003,p232_005,p232_010,p232_020,p232_050,p232_100"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(WORK_DIR / "run_dfn" / "best_qat.pt"))
    p.add_argument("--c-bin", default=str(C_DIR / "model" / "model_int8.bin"))
    p.add_argument("--c-exe", default=str(C_DIR / "build" / "audio_denoise.exe"))
    p.add_argument("--test-dir", default=str(WORK_DIR / "test16k"))
    p.add_argument("--out", default=str(WORK_DIR / "compare"))
    p.add_argument("--names", default=DEFAULT_NAMES)
    return p.parse_args()


def load_model(path):
    ckpt = torch.load(path, map_location="cpu")
    audio = AudioCfg(**ckpt["audio"])
    M = ckpt["erb_M"].numpy()
    col = ckpt["erb_col"].numpy()
    model = DFNet(bands=ckpt["bands"], df_order=ckpt["df_order"],
                  df_bins=ckpt["df_bins"], groups=ckpt["gru_groups"],
                  hidden=ckpt["gru_hidden"])
    has_bn = any(k.endswith(".bn.weight") for k in ckpt["model"])
    if has_bn:
        model.load_state_dict(ckpt["model"])
        model.eval()
        fold_bn(model)
    else:
        fold_bn(model)
        model.load_state_dict(ckpt["model"])
    model.eval()
    return model, audio, M, col, float(ckpt["norm_mean"]), float(ckpt["norm_std"])


def to_pcm16(x):
    """浮点 -> 16 bit PCM -> 浮点，消除写盘量化差异。"""
    y = np.clip(x, -1.0, 1.0)
    y = np.clip(np.rint(y * 32767.0), -32768, 32767).astype(np.int16)
    return y.astype(np.float32) / 32768.0


def compare(a, b):
    """a 相对 b 的误差指标。"""
    n = min(len(a), len(b))
    a = np.ascontiguousarray(a[:n], dtype=np.float32)
    b = np.ascontiguousarray(b[:n], dtype=np.float32)
    d = a - b
    ref = float(np.sum(b.astype(np.float64) ** 2))
    dif = float(np.sum(d.astype(np.float64) ** 2))
    return {
        "si_sdr_db": float(si_sdr(torch.from_numpy(a)[None],
                                  torch.from_numpy(b)[None]).item()),
        "snr_db": float(10.0 * np.log10((ref + 1e-12) / (dif + 1e-12))),
        "max_abs": float(np.max(np.abs(d))),
        "mean_abs": float(np.mean(np.abs(d))),
        "corr": float(np.corrcoef(a, b)[0, 1]) if n > 1 else 1.0,
    }


def quality(est, clean):
    n = min(len(est), len(clean))
    return float(si_sdr(torch.from_numpy(np.ascontiguousarray(est[:n]))[None],
                        torch.from_numpy(np.ascontiguousarray(clean[:n]))[None]).item())


def main():
    args = parse_args()
    model, audio, M, col, mean, std = load_model(args.ckpt)
    max_frames = 1 + int(audio.crop_sec * audio.sr) // audio.hop
    pack = build_pack(model, M, col, mean, std, audio.n_fft, audio.hop,
                      max_frames=max_frames)

    out = Path(args.out)
    for sub in ("c", "py_int8", "py_qat"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # 校验用于对比的参数包与 C 实际加载的完全一致
    tmp = out / "_pack_check.bin"
    write_bin(tmp, pack)
    same = tmp.read_bytes() == Path(args.c_bin).read_bytes()
    tmp.unlink()
    print(f"pack match c/model_int8.bin: {same}")
    if not same:
        print("warning: 参数包与 C 加载文件不一致，对比结果可能无效")

    M_t, col_t = torch.from_numpy(M), torch.from_numpy(col)
    mean_t, std_t = torch.tensor(mean), torch.tensor(std)
    set_quant_mode(model, "qat")
    model.eval()

    rows = []
    for name in args.names.split(","):
        name = name.strip()
        noisy_path = Path(args.test_dir) / "noisy" / f"{name}.wav"
        clean_path = Path(args.test_dir) / "clean" / f"{name}.wav"
        if not noisy_path.exists():
            print(f"skip {name}: 找不到 {noisy_path}")
            continue

        noisy, sr = sf.read(noisy_path, dtype="float32")
        clean, _ = sf.read(clean_path, dtype="float32")
        if sr != audio.sr:
            print(f"skip {name}: 采样率 {sr} != {audio.sr}")
            continue

        wav_t = torch.from_numpy(noisy)
        spec = stft(wav_t.unsqueeze(0), audio)
        n = wav_t.shape[-1]

        with torch.no_grad():
            feat = erb_features(spec.abs(), M_t, mean_t, std_t)
            mask_erb, dfc = model(feat)
            yq = apply_df(spec, mask_erb, dfc, M_t, col_t,
                          model.df_order, model.df_bins)
            est_q = istft(yq, n, audio).squeeze(0).numpy()

        Y = int8_forward(pack, spec.real.numpy()[0], spec.imag.numpy()[0])
        est_r = istft(torch.from_numpy(Y).unsqueeze(0), n, audio).squeeze(0).numpy()

        c_path = out / "c" / f"{name}.wav"
        res = subprocess.run([args.c_exe, args.c_bin, str(noisy_path), str(c_path)],
                             check=True, capture_output=True)
        out_txt = (res.stdout or b"").decode("utf-8", "ignore")
        est_c, _ = sf.read(c_path, dtype="float32")
        pool_kb = re.search(r"pool: need ([0-9.]+) KB", out_txt)
        c_time = re.search(r"process=([0-9.]+)s", out_txt)

        q16, r16, c16 = to_pcm16(est_q), to_pcm16(est_r), to_pcm16(est_c)
        n16, cl16 = to_pcm16(noisy), to_pcm16(clean)

        sf.write(out / "py_int8" / f"{name}.wav", r16, sr, subtype="PCM_16")
        sf.write(out / "py_qat" / f"{name}.wav", q16, sr, subtype="PCM_16")

        row = {
            "name": name,
            "dur_s": round(n / sr, 3),
            "noisy_vs_clean": quality(n16, cl16),
            "py_qat_vs_clean": quality(q16, cl16),
            "py_int8_vs_clean": quality(r16, cl16),
            "c_vs_clean": quality(c16, cl16),
            "c_vs_py_int8": compare(c16, r16),
            "c_vs_py_qat": compare(c16, q16),
            "c_pool_kb": float(pool_kb.group(1)) if pool_kb else None,
            "c_time_s": float(c_time.group(1)) if c_time else None,
        }
        rows.append(row)
        print(f"{name:12s} noisy={row['noisy_vs_clean']:6.2f}  "
              f"pyQAT={row['py_qat_vs_clean']:6.2f}  "
              f"pyINT8={row['py_int8_vs_clean']:6.2f}  "
              f"C={row['c_vs_clean']:6.2f}  "
              f"C-vs-pyINT8={row['c_vs_py_int8']['si_sdr_db']:6.2f} dB  "
              f"max|d|={row['c_vs_py_int8']['max_abs']:.2e}")

    (out / "summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf8")

    lines = [
        "# Python / C 对比结果",
        "",
        "| 文件 | 时长(s) | noisy | pyQAT | pyINT8 | C | C vs pyINT8 (dB) | max|d| | corr |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        d = r["c_vs_py_int8"]
        lines.append(
            f"| {r['name']} | {r['dur_s']:.2f} | {r['noisy_vs_clean']:.2f} | "
            f"{r['py_qat_vs_clean']:.2f} | {r['py_int8_vs_clean']:.2f} | "
            f"{r['c_vs_clean']:.2f} | {d['si_sdr_db']:.2f} | {d['max_abs']:.2e} | "
            f"{d['corr']:.6f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"\n结果目录: {out}")


if __name__ == "__main__":
    main()
