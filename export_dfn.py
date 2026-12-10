"""导出 DeepFilterNet v2 int8 参数包，并用 Python 整数参考做一致性检查。

产物：
  work/run_dfn/dfn_int8.bin            参数包（C 端读取）
  work/run_dfn/dfn_int8_meta.json      维度与 scale 摘要
  c/model/model_int8.bin               C 程序默认路径（可通过 --c-out 修改）
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from denoise.config import AudioCfg, C_DIR, WORK_DIR
from denoise.data import PairedEvalWavs
from denoise.dfn import DFNet, apply_df, erb_features
from denoise.dfn_qat import fold_bn, set_quant_mode
from denoise.dfn_ref import build_pack, int8_forward, write_bin
from denoise.dsp import istft, si_sdr, stft


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default=str(WORK_DIR / "run_dfn" / "best_qat.pt"))
    p.add_argument("--out-dir", type=str, default=str(WORK_DIR / "run_dfn"))
    p.add_argument("--c-out", type=str, default=str(C_DIR / "model"))
    p.add_argument("--verify-items", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu")
    audio = AudioCfg(**ckpt["audio"])
    M = ckpt["erb_M"].numpy()
    col = ckpt["erb_col"].numpy()

    model = DFNet(bands=ckpt["bands"], df_order=ckpt["df_order"], df_bins=ckpt["df_bins"],
                  groups=ckpt["gru_groups"], hidden=ckpt["gru_hidden"])
    has_bn = any(k.endswith(".bn.weight") for k in ckpt["model"])
    if has_bn:
        model.load_state_dict(ckpt["model"])
        model.eval()
        fold_bn(model)
    else:
        fold_bn(model)  # 先移除 BN 子模块，使 state_dict 键与 QAT 检查点一致
        model.load_state_dict(ckpt["model"])
    model.eval()
    mean, std = float(ckpt["norm_mean"]), float(ckpt["norm_std"])
    print(f"ckpt stage={ckpt['stage']} val_sisdr={ckpt['val_sisdr']:.3f} dB "
          f"params={model.num_params()/1e3:.1f}K")

    pack = build_pack(model, M, col, mean, std, audio.n_fft, audio.hop,
                      max_frames=1 + int(audio.crop_sec * audio.sr) // audio.hop)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "dfn_int8.bin"
    write_bin(bin_path, pack)
    print(f"saved {bin_path} ({bin_path.stat().st_size/1024:.1f} KB)")

    c_dir = Path(args.c_out)
    c_dir.mkdir(parents=True, exist_ok=True)
    write_bin(c_dir / "model_int8.bin", pack)
    print(f"saved {c_dir / 'model_int8.bin'}")

    meta = {
        "audio": audio.to_dict(),
        "bands": pack.bands, "df_order": pack.df_order, "df_bins": pack.df_bins,
        "gru_groups": pack.groups, "gru_hidden": pack.hidden,
        "n_conv": len(pack.convs), "n_gru": len(pack.gru), "n_lut": len(pack.luts),
        "norm_mean": pack.norm_mean, "norm_std": pack.norm_std,
        "in_scale": pack.in_scale, "mask_scale": pack.mask_scale,
        "df_scale": pack.df_scale, "s_g": pack.s_g,
        "conv_shapes": [[L.cout, L.cin, L.kh, L.kw, L.stride_h, L.stride_w, L.up]
                        for L in pack.convs],
        "gru_shapes": [[G.cin, G.hidden] for G in pack.gru],
        "df_shape": [pack.df.cout, pack.df.cin],
    }
    with open(out_dir / "dfn_int8_meta.json", "w", encoding="utf8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: meta[k] for k in ("n_conv", "n_gru", "n_lut", "conv_shapes")},
                     indent=2, ensure_ascii=False))

    # 一致性检查：QAT 浮点伪量化 vs 整数参考
    ds = PairedEvalWavs("test", sr=audio.sr, max_items=args.verify_items)
    M_t = torch.from_numpy(M)
    col_t = torch.from_numpy(col)
    mean_t, std_t = torch.tensor(mean), torch.tensor(std)
    set_quant_mode(model, "qat")
    model.eval()
    print("\nQAT(torch) vs int8-reference:")
    for idx in tqdm(range(len(ds)), ncols=80):
        noisy, clean, name = ds[idx]
        spec = stft(noisy.unsqueeze(0), audio)
        with torch.no_grad():
            feat = erb_features(spec.abs(), M_t, mean_t, std_t)
            mask_erb, dfc = model(feat)
            yq = apply_df(spec, mask_erb, dfc, M_t, col_t, model.df_order, model.df_bins)
            est_q = istft(yq, noisy.shape[-1], audio).squeeze(0)
        yr = int8_forward(pack, spec.real.numpy()[0], spec.imag.numpy()[0])
        est_r = istft(torch.from_numpy(yr).unsqueeze(0), noisy.shape[-1], audio).squeeze(0)
        sdr_qr = si_sdr(est_q.unsqueeze(0), est_r.unsqueeze(0)).item()
        sdr_rc = si_sdr(est_r.unsqueeze(0), clean.unsqueeze(0)).item()
        sdr_qc = si_sdr(est_q.unsqueeze(0), clean.unsqueeze(0)).item()
        print(f"  {name}: ref-vs-qat={sdr_qr:.2f} dB  ref-vs-clean={sdr_rc:.2f} dB  "
              f"qat-vs-clean={sdr_qc:.2f} dB")


if __name__ == "__main__":
    main()
