#!/usr/bin/env python3
"""SOTS-Indoor continuation training and evaluation for SFHformer and PoolNet-B."""

import argparse
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fullview_dehaze.data import ContinuationDataset, build_mix50_batches, load_manifest, load_rgb
from fullview_dehaze.losses import norm_fft_loss, poolnet_loss, raw_fft_loss
from fullview_dehaze.metrics import agg_psnr, autocorr_lags, low_band_mse, psnr, scene_bootstrap_ci, sots_pool_grid, ssim_fp64
from fullview_dehaze.models import (
    count_parameters,
    ema_update,
    enable_poolnet_checkpointing,
    load_poolnet,
    load_sfhformer,
    set_eval_bn,
    snapshot_bn_buffers,
    verify_bn_buffers,
)


def lr_schedule(step: int, total_steps: int, peak_lr: float = 1e-5, min_lr: float = 1e-6, warmup: int = 100) -> float:
    if step <= warmup:
        return peak_lr * (step / max(1, warmup))
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.inference_mode()
def _eval_val_mean_psnr(
    model: nn.Module,
    val_pairs: list,
    backbone: str,
    device: torch.device,
) -> float:
    """Evaluate student mean PSNR on development validation frames (Eval mode without modifying train buffers)."""
    was_training = model.training
    model.eval()
    scores = []
    try:
        for pair in val_pairs:
            hazy = load_rgb(pair.hazy_path)
            gt = load_rgb(pair.gt_path)
            if backbone == "sfhformer":
                h, w = hazy.shape[:2]
                nh, nw = h - h % 8, w - w % 8
                top, left = (h - nh) // 2, (w - nw) // 2
                hazy_in = hazy[top : top + nh, left : left + nw]
                gt_eval = gt[top : top + nh, left : left + nw]
                x = torch.from_numpy(hazy_in.transpose(2, 0, 1)[None]).to(device, memory_format=torch.channels_last)
                pred_t = model(x).clamp(0.0, 1.0).cpu()
            else:
                x = torch.from_numpy(hazy.transpose(2, 0, 1)[None]).to(device, memory_format=torch.channels_last)
                h, w = x.shape[-2:]
                ph, pw = (-h) % 4, (-w) % 4
                xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
                pred_t = model(xp)[-1][..., :h, :w].clamp(0.0, 1.0).cpu()
                gt_eval = gt
            pred = pred_t[0].numpy().transpose(1, 2, 0)
            mse = float(np.mean((gt_eval - pred) ** 2))
            scores.append(psnr(mse))
    finally:
        if was_training:
            model.train()
    return float(np.mean(scores))


def train_arm(args: argparse.Namespace, device: torch.device) -> Path:
    train_pairs = load_manifest(args.train_manifest)
    val_pairs = load_manifest(args.val_manifest) if args.val_manifest else None
    if args.backbone == "sfhformer":
        frozen = load_sfhformer(args.model_path, args.ckpt, variant="its", device="cpu")
        micro = 2 if (args.mode == "patch256" and args.micro is None) else (args.micro or 1)
    else:
        frozen = load_poolnet(args.model_path, args.ckpt, device="cpu")
        micro = args.micro or 1

    student = copy.deepcopy(frozen).to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(frozen).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    val_step0_psnr = (
        _eval_val_mean_psnr(student, val_pairs, args.backbone, device) if val_pairs is not None else None
    )
    student.requires_grad_(True).train()
    if not args.train_bn:
        set_eval_bn(student)
    if args.backbone == "poolnet":
        enable_poolnet_checkpointing(student)

    bn_ref = snapshot_bn_buffers(student) if (args.backbone == "sfhformer" and not args.train_bn) else None
    params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr_schedule(1, args.steps), weight_decay=1e-4)

    eff_batch = 8
    dataset = ContinuationDataset(
        train_pairs,
        mode=args.mode,
        steps=args.steps,
        effective_batch=eff_batch,
        full_hw=(456, 616),
        crop_size=256,
        seed=args.seed,
    )
    loader_bs = 1 if args.mode == "mix50" else micro
    loader = DataLoader(dataset, batch_size=loader_bs, shuffle=False, num_workers=args.workers, pin_memory=(device.type == "cuda"))
    stream = iter(loader)

    out_dir = Path(args.out_dir) / f"{args.backbone}_{args.mode}_s{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    loss_fn = norm_fft_loss if args.norm_fft else raw_fft_loss
    max_step = min(args.steps, args.stop_step) if args.stop_step is not None else args.steps

    for step in range(1, max_step + 1):
        lr = lr_schedule(step, args.steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)

        if args.mode == "mix50":
            batches = build_mix50_batches([next(stream) for _ in range(eff_batch)])
        else:
            batches = [next(stream) for _ in range(eff_batch // micro)]

        step_loss = 0.0
        for bx, by in batches:
            bx = bx.to(device, memory_format=torch.channels_last, non_blocking=True)
            by = by.to(device, memory_format=torch.channels_last, non_blocking=True)
            out = student(bx)
            if args.backbone == "poolnet":
                loss = poolnet_loss(out, by, norm_fft=args.norm_fft, downsample_mode="bilinear")
            else:
                loss, _, _ = loss_fn(out, by)
            (loss * (bx.size(0) / eff_batch)).backward()
            step_loss += float(loss.detach()) * (bx.size(0) / eff_batch)

        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        ema_update(ema, student, decay=0.995)
        if bn_ref is not None:
            verify_bn_buffers(student, bn_ref)
            verify_bn_buffers(ema, bn_ref)

        if step % 100 == 0 or step == max_step:
            print(f"[{args.backbone}/{args.mode}] step={step}/{args.steps} lr={lr:.2e} loss={step_loss:.5f}", flush=True)

        if val_pairs is not None and val_step0_psnr is not None and step in (200, 500):
            val_psnr = _eval_val_mean_psnr(student, val_pairs, args.backbone, device)
            delta_val = val_psnr - val_step0_psnr
            print(f"[{args.backbone}/{args.mode}] val step={step} mean_psnr={val_psnr:.4f} delta={delta_val:+.4f}", flush=True)
            if delta_val < -abs(args.val_collapse_drop):
                print(f"[{args.backbone}/{args.mode}] early stopping at step={step} (val drop exceeds {args.val_collapse_drop:.2f} dB)", flush=True)
                break

    torch.save(ema.state_dict(), out_dir / "ema_final.pt")
    torch.save(student.state_dict(), out_dir / "student_final.pt")
    return out_dir / "ema_final.pt"


@torch.inference_mode()
def evaluate(args: argparse.Namespace, ckpt_paths: dict[str, Path | None], device: torch.device) -> None:
    pairs = load_manifest(args.test_manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_out = []
    arm_psnrs: dict[str, list[float]] = {k: [] for k in ckpt_paths}
    arm_mses: dict[str, list[float]] = {k: [] for k in ckpt_paths}
    scenes = [p.scene for p in pairs]

    for arm_name, weights_path in ckpt_paths.items():
        if args.backbone == "sfhformer":
            model = load_sfhformer(args.model_path, args.ckpt if weights_path is None else None, variant="its", device=device)
            if weights_path is not None:
                model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
        else:
            model = load_poolnet(args.model_path, args.ckpt if weights_path is None else None, device=device)
            if weights_path is not None:
                model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
        model.eval()

        for pair in pairs:
            hazy = load_rgb(pair.hazy_path)
            gt = load_rgb(pair.gt_path)
            if args.backbone == "sfhformer":
                h, w = hazy.shape[:2]
                nh, nw = h - h % 8, w - w % 8
                top, left = (h - nh) // 2, (w - nw) // 2
                hazy_in = hazy[top : top + nh, left : left + nw]
                gt_eval = gt[top : top + nh, left : left + nw]
                x = torch.from_numpy(hazy_in.transpose(2, 0, 1)[None]).to(device, memory_format=torch.channels_last)
                pred_t = model(x).clamp(0.0, 1.0).cpu()
                pool_hw = (nh // 2, nw // 2)
            else:
                x = torch.from_numpy(hazy.transpose(2, 0, 1)[None]).to(device, memory_format=torch.channels_last)
                h, w = x.shape[-2:]
                ph, pw = (-h) % 4, (-w) % 4
                xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
                pred_t = model(xp)[-1][..., :h, :w].clamp(0.0, 1.0).cpu()
                gt_eval = gt
                pool_hw = sots_pool_grid(h, w)

            pred = pred_t[0].numpy().transpose(1, 2, 0)
            err = gt_eval - pred
            mse = float(np.mean(err**2))
            gt_t = torch.from_numpy(gt_eval.transpose(2, 0, 1)[None])
            pred_pooled = F.adaptive_avg_pool2d(pred_t, pool_hw)[0].numpy().transpose(1, 2, 0)
            gt_pooled = F.adaptive_avg_pool2d(gt_t, pool_hw)[0].numpy().transpose(1, 2, 0)
            ssim_val = ssim_fp64(pred_pooled, gt_pooled)
            lf_mse = low_band_mse(err, radius=0.05, include_dc=True)
            lags = autocorr_lags(err, lags=(32, 64))

            arm_psnrs[arm_name].append(psnr(mse))
            arm_mses[arm_name].append(mse)
            rows_out.append({
                "arm": arm_name,
                "img_id": pair.img_id,
                "scene": pair.scene,
                "psnr": psnr(mse),
                "mse": mse,
                "ssim_pooled_fp64": ssim_val,
                "low_band_mse": lf_mse,
                **lags,
            })

    summary = {"params": count_parameters(model), "arms": {}}
    for arm_name in ckpt_paths:
        summary["arms"][arm_name] = {
            "mean_psnr": float(np.mean(arm_psnrs[arm_name])),
            "agg_psnr": agg_psnr(arm_mses[arm_name]),
        }
        if "frozen" in arm_psnrs and arm_name != "frozen":
            deltas = np.array(arm_psnrs[arm_name]) - np.array(arm_psnrs["frozen"])
            d, lo, hi = scene_bootstrap_ci(deltas, scenes)
            summary["arms"][arm_name]["delta_vs_frozen_ci95"] = [d, lo, hi]

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "per_image.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"Saved evaluation summary to {out_dir / 'summary.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="SOTS-Indoor continuation training and evaluation.")
    ap.add_argument("--backbone", choices=("sfhformer", "poolnet"), required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train-manifest", required=True)
    ap.add_argument("--test-manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=("patch256", "mix50", "fullview"), default="fullview")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--stop-step", type=int, default=None, help="Early-stop step along the --steps LR schedule without compressing cosine decay")
    ap.add_argument("--val-manifest", default=None, help="Optional dev manifest checked at steps 200/500 for >0.50 dB student collapse")
    ap.add_argument("--val-collapse-drop", type=float, default=0.5, help="Early-stop threshold in dB below frozen validation PSNR")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--micro", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--norm-fft", action="store_true")
    ap.add_argument("--train-bn", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-ckpt", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)

    ckpts: dict[str, Path | None] = {"frozen": None}
    if args.eval_only:
        if args.eval_ckpt:
            ckpts["adapted"] = Path(args.eval_ckpt)
    else:
        ckpts[args.mode] = train_arm(args, device)
    evaluate(args, ckpts, device)


if __name__ == "__main__":
    main()
