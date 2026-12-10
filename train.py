"""训练入口：先训练浮点模型，再做 LSQ 量化感知训练（QAT）。"""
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

from denoise.config import AudioCfg, ModelCfg, WORK_DIR
from denoise.data import PairedEvalWavs, PairedWavs
from denoise.dsp import istft, log_mag_stats, si_sdr, stft
from denoise.model import Denoiser, calibrate, set_quant_mode


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default=str(WORK_DIR / "run"))
    p.add_argument("--epochs-float", type=int, default=10)
    p.add_argument("--epochs-qat", type=int, default=6)
    p.add_argument("--steps-per-epoch", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--crop", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr-qat", type=float, default=2e-4)
    p.add_argument("--channels", type=int, default=32)
    p.add_argument("--dilations", type=str, default="1,2,4,8,16,32")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-items", type=int, default=40)
    p.add_argument("--val-speakers", type=str, default="p226,p227")
    p.add_argument("--sdr-weight", type=float, default=0.02)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def make_optimizer(model, lr):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if "scale" in n else decay).append(p)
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
    items = []
    for i in range(min(limit, len(ds))):
        items.append(ds[i])
    return items


@torch.no_grad()
def evaluate(model, items, device, cfg, mean, std, mode):
    set_quant_mode(model, mode)
    model.eval()
    scores = []
    for noisy, clean, _ in items:
        noisy = noisy.unsqueeze(0).to(device)
        spec = stft(noisy, cfg)
        x = ((torch.log1p(spec.abs()) - mean) / std).unsqueeze(1)
        mask = model(x)
        est = istft(spec * mask.squeeze(1), noisy.shape[-1], cfg)
        scores.append(si_sdr(est, clean.unsqueeze(0).to(device)).item())
    set_quant_mode(model, "none")
    model.train()
    return float(np.mean(scores)) if scores else 0.0


def run_epoch(model, loader, opt, sched, device, cfg, mean, std, sdr_weight, max_steps, desc):
    model.train()
    total, n = 0.0, 0
    t0 = time.time()
    bar = tqdm(total=max_steps, desc=desc, ncols=90)
    for step, (noisy, clean) in enumerate(loader):
        if step >= max_steps:
            break
        noisy, clean = noisy.to(device), clean.to(device)
        spec_n = stft(noisy, cfg)
        spec_c = stft(clean, cfg)
        mag_n = spec_n.abs()
        x = ((torch.log1p(mag_n) - mean) / std).unsqueeze(1)
        mask = model(x)
        est_spec = spec_n * mask.squeeze(1)
        est_mag = est_spec.abs()
        clean_mag = spec_c.abs()
        loss_mag = F.l1_loss(torch.log1p(est_mag), torch.log1p(clean_mag))
        est_wav = istft(est_spec, noisy.shape[-1], cfg)
        loss_sdr = -si_sdr(est_wav, clean).mean()
        loss = loss_mag + sdr_weight * loss_sdr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        total += loss.item()
        n += 1
        bar.update(1)
        bar.set_postfix(loss=f"{total / n:.4f}", sdr=f"{-loss_sdr.item():.2f}")
    bar.close()
    return total / max(1, n), time.time() - t0


def save_ckpt(path, model, args, audio, model_cfg, mean, std, stage, val):
    torch.save({
        "model": model.state_dict(),
        "audio": audio.to_dict(),
        "model_cfg": model_cfg.to_dict(),
        "norm_mean": mean,
        "norm_std": std,
        "stage": stage,
        "val_sisdr": val,
        "args": vars(args),
    }, path)


def main():
    args = parse_args()
    if args.smoke:
        args.epochs_float = 1
        args.epochs_qat = 1
        args.steps_per_epoch = 20
        args.val_items = 5
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"device={device}  torch={torch.__version__}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_speakers = tuple(s.strip() for s in args.val_speakers.split(",") if s.strip())

    audio = AudioCfg(crop_sec=args.crop)
    dilations = tuple(int(v) for v in args.dilations.split(","))
    model_cfg = ModelCfg(channels=args.channels, dilations=dilations)

    train_ds = PairedWavs("train28", sr=audio.sr, crop_sec=args.crop,
                          train=True, exclude_speakers=val_speakers)
    print(f"train utterances={len(train_ds)}  val speakers={val_speakers}")
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0), prefetch_factor=4 if args.workers > 0 else None,
    )

    # 归一化统计（噪声 log-magnitude）
    stat_ds = PairedWavs("train28", sr=audio.sr, crop_sec=4.0, train=False,
                         exclude_speakers=val_speakers, max_items=100)
    stat_wavs = [stat_ds[i][0] for i in range(min(100, len(stat_ds)))]
    mean, std = log_mag_stats(stat_wavs, audio, max_items=100)
    mean_t, std_t = torch.tensor(mean, device=device), torch.tensor(std, device=device)
    print(f"norm mean={mean:.4f} std={std:.4f}")

    val_items = make_val_items("train28", val_speakers, args.val_items)
    with torch.no_grad():
        noisy_scores = []
        for noisy, clean, _ in val_items:
            noisy_scores.append(si_sdr(noisy.unsqueeze(0), clean.unsqueeze(0)).item())
    print(f"noisy val SI-SDR={np.mean(noisy_scores):.3f} dB")

    model = Denoiser(channels=model_cfg.channels, dilations=model_cfg.dilations).to(device)
    print(f"model params={model.num_params()/1e3:.1f}K")

    total_steps = args.epochs_float * args.steps_per_epoch
    opt = make_optimizer(model, args.lr)
    sched = make_scheduler(opt, total_steps)
    best_val = -1e9
    best_path = out_dir / "best_float.pt"

    for epoch in range(1, args.epochs_float + 1):
        loss, dt = run_epoch(model, loader, opt, sched, device, audio, mean_t, std_t,
                             args.sdr_weight, args.steps_per_epoch,
                             f"float {epoch}/{args.epochs_float}")
        val = evaluate(model, val_items, device, audio, mean_t, std_t, "none")
        print(f"[float {epoch}] loss={loss:.4f} val_sisdr={val:.3f} dB  "
              f"lr={sched.get_last_lr()[0]:.2e}  {dt:.0f}s")
        if val > best_val:
            best_val = val
            save_ckpt(best_path, model, args, audio, model_cfg, mean, std, "float", val)
            print(f"  saved {best_path}")

    # ---------- QAT ----------
    if args.epochs_qat > 0:
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"load best float (val={best_val:.3f} dB), calibrating LSQ scales ...")

        def calib_batches():
            it = iter(loader)
            for _ in range(20):
                yield next(it)[0]

        calibrate(model, calib_batches(), device, audio, mean_t, std_t)
        set_quant_mode(model, "qat")
        val_q = evaluate(model, val_items, device, audio, mean_t, std_t, "qat")
        print(f"QAT init (calibrated) val SI-SDR={val_q:.3f} dB")

        total_steps = args.epochs_qat * args.steps_per_epoch
        opt = make_optimizer(model, args.lr_qat)
        sched = make_scheduler(opt, total_steps, warmup=50)
        best_qat = val_q

        for epoch in range(1, args.epochs_qat + 1):
            set_quant_mode(model, "qat")
            loss, dt = run_epoch(model, loader, opt, sched, device, audio, mean_t, std_t,
                                 args.sdr_weight, args.steps_per_epoch,
                                 f"qat {epoch}/{args.epochs_qat}")
            val = evaluate(model, val_items, device, audio, mean_t, std_t, "qat")
            print(f"[qat {epoch}] loss={loss:.4f} val_sisdr={val:.3f} dB  "
                  f"lr={sched.get_last_lr()[0]:.2e}  {dt:.0f}s")
            save_ckpt(out_dir / "last_qat.pt", model, args, audio, model_cfg,
                      mean, std, "qat", val)
            if val > best_qat:
                best_qat = val
                save_ckpt(out_dir / "best_qat.pt", model, args, audio, model_cfg,
                          mean, std, "qat", val)
                print(f"  saved best_qat.pt ({val:.3f} dB)")
        print(f"QAT done, best val SI-SDR={best_qat:.3f} dB")

    with open(out_dir / "train_summary.json", "w", encoding="utf8") as f:
        json.dump({
            "best_float_val_sisdr": best_val,
            "norm_mean": mean, "norm_std": std,
            "audio": audio.to_dict(), "model": model_cfg.to_dict(),
            "noisy_val_sisdr": float(np.mean(noisy_scores)),
        }, f, indent=2)


if __name__ == "__main__":
    main()
