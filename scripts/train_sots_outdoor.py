#!/usr/bin/env python3
"""De-leaked RESIDE OTS continuation and SOTS-Outdoor evaluation for SFHformer-OTS."""

import argparse
import copy
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fullview_dehaze.data import ContinuationDataset, center_crop_to_multiple, load_manifest, load_rgb
from fullview_dehaze.losses import norm_fft_loss, raw_fft_loss
from fullview_dehaze.metrics import agg_psnr, autocorr_lags, low_band_mse, paired_comparison, psnr, scene_bootstrap_ci, ssim_fp64, ssim_pooled_fp32
from fullview_dehaze.models import (
    count_parameters,
    ema_update,
    enable_gradient_checkpointing,
    load_sfhformer,
    set_eval_bn,
    set_gradient_checkpointing_enabled,
    snapshot_bn_buffers,
    verify_bn_buffers,
)


def lr_schedule(step: int, total_steps: int = 1000) -> float:
    if step <= 100:
        return 1e-5 * (step / 100.0)
    return 1e-6 + 0.5 * (1e-5 - 1e-6) * (1.0 + math.cos(math.pi * (step - 100) / max(1, total_steps - 100)))


def train_arm(args: argparse.Namespace, device: torch.device) -> Path:
    train_pairs = load_manifest(args.train_manifest)
    frozen = load_sfhformer(args.model_path, args.ckpt, variant="ots", device="cpu")

    student = copy.deepcopy(frozen).to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(frozen).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    student.requires_grad_(True).train()
    set_eval_bn(student)
    if args.ckpt_area_threshold > 0:
        enable_gradient_checkpointing(student, module_types=("OurBlock",))

    bn_ref = snapshot_bn_buffers(student)
    params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr_schedule(1, args.steps), weight_decay=1e-4)

    eff_batch = 8
    dataset = ContinuationDataset(
        train_pairs,
        mode=args.mode,
        steps=args.steps,
        effective_batch=eff_batch,
        full_hw=None,
        crop_size=256,
        seed=args.seed,
        div_align=8,
    )
    loader = DataLoader(dataset, batch_size=args.micro, shuffle=False, num_workers=args.workers, pin_memory=(device.type == "cuda"))
    stream = iter(loader)

    out_dir = Path(args.out_dir) / f"ots_{args.mode}_s{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    loss_fn = norm_fft_loss if args.norm_fft else raw_fft_loss

    for step in range(1, args.steps + 1):
        lr = lr_schedule(step, args.steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _ in range(eff_batch // args.micro):
            bx, by = next(stream)
            if args.ckpt_area_threshold > 0:
                set_gradient_checkpointing_enabled(student, (bx.shape[-2] * bx.shape[-1]) > args.ckpt_area_threshold)
            bx = bx.to(device, memory_format=torch.channels_last, non_blocking=True)
            by = by.to(device, memory_format=torch.channels_last, non_blocking=True)
            loss, _, _ = loss_fn(student(bx), by)
            (loss * (bx.size(0) / eff_batch)).backward()
            step_loss += float(loss.detach()) * (bx.size(0) / eff_batch)

        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        ema_update(ema, student, decay=0.995)
        verify_bn_buffers(student, bn_ref)
        verify_bn_buffers(ema, bn_ref)

        if step % 100 == 0 or step == args.steps:
            print(f"[OTS/{args.mode}] step={step}/{args.steps} lr={lr:.2e} loss={step_loss:.5f}", flush=True)

    torch.save(ema.state_dict(), out_dir / "ema_final.pt")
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
        model = load_sfhformer(args.model_path, args.ckpt if weights_path is None else None, variant="ots", device=device)
        if weights_path is not None:
            model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
        model.eval()

        for pair in pairs:
            hazy = center_crop_to_multiple(load_rgb(pair.hazy_path), 8)
            gt = center_crop_to_multiple(load_rgb(pair.gt_path), 8)
            x = torch.from_numpy(hazy.transpose(2, 0, 1)[None]).to(device, memory_format=torch.channels_last)
            pred_t = model(x).clamp(0.0, 1.0).cpu()
            pred = pred_t[0].numpy().transpose(1, 2, 0)
            err = gt - pred
            mse = float(np.mean(err**2))

            h, w = gt.shape[:2]
            factor = max(1, round(min(h, w) / 256))
            pool_hw = (h // factor, w // factor)
            gt_t = torch.from_numpy(gt.transpose(2, 0, 1)[None])
            ssim_off_fp32 = ssim_pooled_fp32(pred_t, gt_t, pool_hw=pool_hw)
            ssim_off = ssim_fp64(
                F.adaptive_avg_pool2d(pred_t, pool_hw)[0].numpy().transpose(1, 2, 0),
                F.adaptive_avg_pool2d(gt_t, pool_hw)[0].numpy().transpose(1, 2, 0),
            )
            ssim_native = ssim_fp64(pred, gt)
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
                "ssim_official_pooled": ssim_off_fp32,
                "ssim_pooled_fp64": ssim_off,
                "ssim_native_fp64": ssim_native,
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
    print(f"Saved SOTS-Outdoor summary to {out_dir / 'summary.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="SOTS-Outdoor continuation training and evaluation.")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train-manifest", required=True, help="De-leaked OTS training manifest")
    ap.add_argument("--test-manifest", required=True, help="SOTS-Outdoor test manifest")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=("patch256", "fullview"), default="fullview")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--micro", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--norm-fft", action="store_true")
    ap.add_argument("--ckpt-area-threshold", type=int, default=300_000)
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
