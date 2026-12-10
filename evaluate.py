"""评估：噪声 / 浮点 / QAT / ONNX-int8 的 SI-SDR 与 PESQ，以及 C 输出目录评估。"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pesq import pesq
from tqdm import tqdm

from denoise.config import AudioCfg, WORK_DIR
from denoise.data import PairedEvalWavs
from denoise.dsp import istft, si_sdr, stft
from denoise.model import Denoiser, set_quant_mode


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default=str(WORK_DIR / "run" / "best_qat.pt"))
    p.add_argument("--onnx", type=str, default=str(WORK_DIR / "denoise_int8.onnx"))
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--save-dir", type=str, default="")
    p.add_argument("--enh-dir", type=str, default="")
    p.add_argument("--clean-dir", type=str, default="")
    p.add_argument("--ref-dir", type=str, default="")
    p.add_argument("--no-pesq", action="store_true")
    return p.parse_args()


def pesq_score(ref, est, sr):
    try:
        return pesq(sr, ref, est, "wb")
    except Exception:
        return float("nan")


def enhance_torch(model, noisy, device, audio, mean, std, mode):
    set_quant_mode(model, mode)
    model.eval()
    with torch.no_grad():
        x = noisy.unsqueeze(0).to(device)
        spec = stft(x, audio)
        z = ((torch.log1p(spec.abs()) - mean) / std).unsqueeze(1)
        mask = model(z)
        est = istft(spec * mask.squeeze(1), x.shape[-1], audio)
    return est.squeeze(0).cpu().numpy()


def enhance_onnx(sess, noisy, audio, mean, std):
    spec = stft(noisy.unsqueeze(0), audio)
    z = ((torch.log1p(spec.abs()) - mean) / std).unsqueeze(1).numpy()
    mask = sess.run(None, {"input": z})[0]
    spec_np = spec.numpy()
    est_spec = spec_np * mask[0]
    est = istft(torch.from_numpy(est_spec), len(noisy), audio)
    return est.squeeze(0).numpy()


def eval_model(args):
    import onnxruntime as ort
    ckpt = torch.load(args.ckpt, map_location="cpu")
    audio = AudioCfg(**ckpt["audio"])
    mc = ckpt["model_cfg"]
    model = Denoiser(channels=mc["channels"], dilations=tuple(mc["dilations"]))
    model.load_state_dict(ckpt["model"])
    mean = torch.tensor(float(ckpt["norm_mean"]))
    std = torch.tensor(float(ckpt["norm_std"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])

    ds = PairedEvalWavs(args.split, sr=audio.sr, max_items=args.limit)
    names = ["noisy", "float", "qat", "onnx_int8"]
    res = {k: {"sdr": [], "pesq": []} for k in names}
    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    for idx in tqdm(range(len(ds)), ncols=90):
        noisy, clean, fname = ds[idx]
        ref = clean.numpy()
        outs = {
            "noisy": noisy.numpy(),
            "float": enhance_torch(model, noisy, device, audio, mean, std, "none"),
            "qat": enhance_torch(model, noisy, device, audio, mean, std, "qat"),
            "onnx_int8": enhance_onnx(sess, noisy, audio, mean, std),
        }
        for k, est in outs.items():
            res[k]["sdr"].append(si_sdr(torch.from_numpy(est).unsqueeze(0),
                                        torch.from_numpy(ref).unsqueeze(0)).item())
            if not args.no_pesq:
                res[k]["pesq"].append(pesq_score(ref, est, audio.sr))
        if save_dir:
            sf.write(save_dir / fname, outs["onnx_int8"], audio.sr, subtype="PCM_16")

    print(f"\n{args.split}: {len(ds)} utterances")
    print(f"{'system':<12}{'SI-SDR(dB)':>12}{'PESQ':>10}")
    for k in names:
        print(f"{k:<12}{np.nanmean(res[k]['sdr']):>12.3f}{np.nanmean(res[k]['pesq']):>10.3f}")


def eval_dirs(args):
    enh = Path(args.enh_dir)
    clean = Path(args.clean_dir)
    ref = Path(args.ref_dir) if args.ref_dir else None
    sdrs, pesqs, ref_sdrs = [], [], []
    files = sorted(p for p in enh.glob("*.wav"))
    for p in tqdm(files, ncols=90):
        cp = clean / p.name
        if not cp.exists():
            continue
        est, sr = sf.read(p, dtype="float32")
        gt, _ = sf.read(cp, dtype="float32")
        n = min(len(est), len(gt))
        est, gt = est[:n], gt[:n]
        sdrs.append(si_sdr(torch.from_numpy(est).unsqueeze(0),
                           torch.from_numpy(gt).unsqueeze(0)).item())
        if not args.no_pesq:
            pesqs.append(pesq_score(gt, est, sr))
        if ref is not None:
            rp = ref / p.name
            if rp.exists():
                r, _ = sf.read(rp, dtype="float32")
                m = min(len(est), len(r))
                ref_sdrs.append(si_sdr(torch.from_numpy(est[:m]).unsqueeze(0),
                                       torch.from_numpy(r[:m]).unsqueeze(0)).item())
    print(f"\n{enh}  ({len(sdrs)} files)")
    print(f"SI-SDR vs clean: {np.nanmean(sdrs):.3f} dB   PESQ: {np.nanmean(pesqs):.3f}")
    if ref_sdrs:
        print(f"SI-SDR vs python-int8 reference: {np.nanmean(ref_sdrs):.2f} dB")


def main():
    args = parse_args()
    if args.enh_dir:
        eval_dirs(args)
    else:
        eval_model(args)


if __name__ == "__main__":
    main()
