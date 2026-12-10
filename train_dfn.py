"""DeepFilterNet 训练入口：浮点训练 -> 折叠 BN -> 校准 -> LSQ-QAT。

用法示例：
  python train_dfn.py --smoke                       # 冒烟（少量 step）
  python train_dfn.py --epochs-float 12 --epochs-qat 8
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from denoise.config import AudioCfg, WORK_DIR
from denoise.data import PairedEvalWavs, PairedWavs
from denoise.dfn import DFNet, apply_df, erb_features, erb_stats
from denoise.dfn_qat import calibrate, fold_bn, set_quant_mode
from denoise.dsp import istft, si_sdr, stft
from denoise.erb import build_erb


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default=str(WORK_DIR / "run_dfn"))
    p.add_argument("--epochs-float", type=int, default=12)
    p.add_argument("--epochs-qat", type=int, default=8)
    p.add_argument("--steps-per-epoch", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--crop", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr-qat", type=float, default=2e-4)
    p.add_argument("--bands", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-items", type=int, default=30)
    p.add_argument("--val-speakers", type=str, default="p226,p227")
    p.add_argument("--sdr-weight", type=float, default=0.02)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def make_optimizer(model, lr):
    decay, no_decay = [], []
    for n, prm in model.named_parameters():
        (no_decay if "scale" in n else decay).append(prm)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": 1e-4},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr, betas=(0.9, 0.98))


def make_scheduler(opt, total_steps, warmup=100):
    def fn(step):
        if step < warmup:
            return (step + 1) / warmup
        t = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


def make_val_items(split, speakers, limit):
    ds = PairedEvalWavs(split=split, sr=16000, exclude_speakers=speakers)
    return [ds[i] for i in range(min(limit, len(ds)))]


def forward_loss(model, noisy, clean, cfg, M, col, mean, std, sdr_weight):
    spec_n = stft(noisy, cfg)
    spec_c = stft(clean, cfg)
    feat = erb_features(spec_n.abs(), M, mean, std)
    mask_erb, dfc = model(feat)
    y = apply_df(spec_n, mask_erb, dfc, M, col, model.df_order, model.df_bins)
    loss_mag = F.l1_loss(torch.log1p(y.abs()), torch.log1p(spec_c.abs()))
    est = istft(y, noisy.shape[-1], cfg)
    loss_sdr = -si_sdr(est, clean).mean()
    return loss_mag + sdr_weight * loss_sdr, -loss_sdr.item()


def run_epoch(model, loader, opt, sched, device, cfg, M, col, mean, std,
              sdr_weight, max_steps, desc):
    model.train()
    total, n, sdr = 0.0, 0, 0.0
    t0 = time.time()
    bar = tqdm(total=max_steps, desc=desc, ncols=90)
    for step, (noisy, clean) in enumerate(loader):
        if step >= max_steps:
            break
        noisy, clean = noisy.to(device), clean.to(device)
        loss, s = forward_loss(model, noisy, clean, cfg, M, col, mean, std, sdr_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        total += loss.item()
        sdr += s
        n += 1
        bar.update(1)
        bar.set_postfix(loss=f"{total / n:.4f}", sdr=f"{sdr / n:.2f}")
    bar.close()
    return total / max(1, n), sdr / max(1, n), time.time() - t0


@torch.no_grad()
def evaluate(model, items, device, cfg, M, col, mean, std, mode):
    set_quant_mode(model, mode)
    model.eval()
    scores = []
    for noisy, clean, _ in items:
        noisy = noisy.unsqueeze(0).to(device)
        spec = stft(noisy, cfg)
        feat = erb_features(spec.abs(), M, mean, std)
        mask_erb, dfc = model(feat)
        y = apply_df(spec, mask_erb, dfc, M, col, model.df_order, model.df_bins)
        est = istft(y, noisy.shape[-1], cfg)
        scores.append(si_sdr(est, clean.unsqueeze(0).to(device)).item())
    set_quant_mode(model, "none")
    model.train()
    return float(np.mean(scores)) if scores else 0.0


def save_ckpt(path, model, audio, mean, std, M, col, stage, val, args):
    torch.save({
        "model": model.state_dict(),
        "audio": audio.to_dict(),
        "norm_mean": mean,
        "norm_std": std,
        "erb_M": M.cpu(),
        "erb_col": col.cpu(),
        "bands": model.bands,
        "df_order": model.df_order,
        "df_bins": model.df_bins,
        "gru_groups": model.groups,
        "gru_hidden": model.hidden,
        "stage": stage,
        "val_sisdr": val,
        "args": vars(args),
    }, path)


def main():
    args = parse_args()
    if args.smoke:
        args.epochs_float = 1
        args.epochs_qat = 1
        args.steps_per_epoch = 15
        args.val_items = 4
        args.batch_size = min(args.batch_size, 4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"device={device}  torch={torch.__version__}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_speakers = tuple(s.strip() for s in args.val_speakers.split(",") if s.strip())

    audio = AudioCfg(crop_sec=args.crop)
    M, col = build_erb(audio.n_freq, bands=args.bands, sr=audio.sr, n_fft=audio.n_fft)
    M_t, col_t = torch.from_numpy(M), torch.from_numpy(col)
    M_dev, col_dev = M_t.to(device), col_t.to(device)

    train_ds = PairedWavs("train28", sr=audio.sr, crop_sec=args.crop,
                          train=True, exclude_speakers=val_speakers)
    print(f"train utterances={len(train_ds)}  val speakers={val_speakers}")
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.workers, pin_memory=(device.type == "cuda"),
                        persistent_workers=(args.workers > 0),
                        prefetch_factor=4 if args.workers > 0 else None)

    stat_ds = PairedWavs("train28", sr=audio.sr, crop_sec=4.0, train=False,
                         exclude_speakers=val_speakers, max_items=100)
    stat_wavs = [stat_ds[i][0] for i in range(min(80, len(stat_ds)))]
    mean, std = erb_stats(stat_wavs, audio, M_t)
    mean_t, std_t = torch.tensor(mean, device=device), torch.tensor(std, device=device)
    print(f"ERB norm mean={mean:.4f} std={std:.4f}")

    val_items = make_val_items("train28", val_speakers, args.val_items)
    with torch.no_grad():
        noisy_scores = [si_sdr(n.unsqueeze(0), c.unsqueeze(0)).item() for n, c, _ in val_items]
    print(f"noisy val SI-SDR={np.mean(noisy_scores):.3f} dB")

    model = DFNet(bands=args.bands).to(device)
    print(f"model params={model.num_params()/1e3:.1f}K")

    total_steps = args.epochs_float * args.steps_per_epoch
    opt = make_optimizer(model, args.lr)
    sched = make_scheduler(opt, total_steps)
    best_val = -1e9
    best_path = out_dir / "best_float.pt"

    for epoch in range(1, args.epochs_float + 1):
        loss, tr_sdr, dt = run_epoch(model, loader, opt, sched, device, audio,
                                     M_dev, col_dev, mean_t, std_t, args.sdr_weight,
                                     args.steps_per_epoch, f"float {epoch}/{args.epochs_float}")
        val = evaluate(model, val_items, device, audio, M_dev, col_dev, mean_t, std_t, "none")
        print(f"[float {epoch}] loss={loss:.4f} train_sdr={tr_sdr:.2f} "
              f"val_sisdr={val:.3f} dB  lr={sched.get_last_lr()[0]:.2e}  {dt:.0f}s")
        if val > best_val:
            best_val = val
            save_ckpt(best_path, model, audio, mean, std, M_t, col_t, "float", val, args)
            print(f"  saved {best_path}")

    if args.epochs_qat > 0:
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        fold_bn(model)
        print(f"folded BN, calibrating LSQ scales (float val={best_val:.3f} dB) ...")

        def calib_batches():
            for i, (noisy, _) in enumerate(loader):
                if i >= 20:
                    break
                spec = stft(noisy.to(device), audio)
                yield erb_features(spec.abs(), M_dev, mean_t, std_t)

        calibrate(model, calib_batches())
        set_quant_mode(model, "qat")
        val_q = evaluate(model, val_items, device, audio, M_dev, col_dev, mean_t, std_t, "qat")
        print(f"QAT init (calibrated) val SI-SDR={val_q:.3f} dB")

        total_steps = args.epochs_qat * args.steps_per_epoch
        opt = make_optimizer(model, args.lr_qat)
        sched = make_scheduler(opt, total_steps, warmup=50)
        best_qat = val_q

        for epoch in range(1, args.epochs_qat + 1):
            set_quant_mode(model, "qat")
            loss, tr_sdr, dt = run_epoch(model, loader, opt, sched, device, audio,
                                         M_dev, col_dev, mean_t, std_t, args.sdr_weight,
                                         args.steps_per_epoch,
                                         f"qat {epoch}/{args.epochs_qat}")
            val = evaluate(model, val_items, device, audio, M_dev, col_dev, mean_t, std_t, "qat")
            print(f"[qat {epoch}] loss={loss:.4f} train_sdr={tr_sdr:.2f} "
                  f"val_sisdr={val:.3f} dB  lr={sched.get_last_lr()[0]:.2e}  {dt:.0f}s")
            save_ckpt(out_dir / "last_qat.pt", model, audio, mean, std, M_t, col_t, "qat", val, args)
            if val > best_qat:
                best_qat = val
                save_ckpt(out_dir / "best_qat.pt", model, audio, mean, std, M_t, col_t,
                          "qat", val, args)
                print(f"  saved best_qat.pt ({val:.3f} dB)")
        print(f"QAT done, best val SI-SDR={best_qat:.3f} dB")

    with open(out_dir / "train_summary.json", "w", encoding="utf8") as f:
        json.dump({
            "best_float_val_sisdr": best_val,
            "norm_mean": mean, "norm_std": std,
            "audio": audio.to_dict(),
            "bands": args.bands,
            "noisy_val_sisdr": float(np.mean(noisy_scores)),
        }, f, indent=2)


if __name__ == "__main__":
    main()
