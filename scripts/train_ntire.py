#!/usr/bin/env python3
"""Short-budget NTIRE real-haze continuation (DENSE-HAZE, NH-HAZE, O-HAZE) and dual-profile evaluation."""

import argparse
import copy
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fullview_dehaze.data import ContinuationDataset, load_manifest, load_rgb
from fullview_dehaze.losses import norm_fft_loss, poolnet_loss
from fullview_dehaze.metrics import lf8_mse, psnr, ssim_fp64, ssim_pooled_fp32
from fullview_dehaze.models import (
    ema_update,
    enable_gradient_checkpointing,
    enable_poolnet_checkpointing,
    load_poolnet,
    load_sfhformer,
    set_eval_bn,
    snapshot_bn_buffers,
    verify_bn_buffers,
)


def lr_schedule(step: int, total_steps: int, peak_lr: float, min_lr: float = 1e-6, warmup: int = 0) -> float:
    if warmup > 0 and step <= warmup:
        return peak_lr * (step / warmup)
    denom = max(1, total_steps - warmup)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * (step - warmup) / denom))


def train_arm(args: argparse.Namespace, device: torch.device) -> Path:
    train_pairs = load_manifest(args.train_manifest)
    if args.backbone == "poolnet":
        base = load_poolnet(args.model_path, args.ckpt, device="cpu")
        peak_lr, warmup, full_hw = 1e-5, 50, (1200, 1600)
    else:
        variant = "ots"
        base = load_sfhformer(args.model_path, args.init_ckpt or args.ckpt, variant=variant, device="cpu")
        peak_lr = 1e-5 if args.init_ckpt else 5e-5
        warmup, full_hw = 0, (800, 800)

    student = copy.deepcopy(base).to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(base).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    student.requires_grad_(True).train()
    set_eval_bn(student)
    if args.backbone == "poolnet":
        enable_poolnet_checkpointing(student)
    else:
        enable_gradient_checkpointing(student, module_types=("OurBlock",))

    bn_ref = snapshot_bn_buffers(student)
    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=lr_schedule(1, args.steps, peak_lr, warmup=warmup), weight_decay=1e-4)

    eff_batch = 8
    dataset = ContinuationDataset(
        train_pairs,
        mode="patch256" if args.mode == "patch256" else "fullview",
        steps=args.steps,
        effective_batch=eff_batch,
        full_hw=full_hw,
        crop_size=256,
        seed=args.seed,
        random_full_crop=(args.mode == "large800"),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=(device.type == "cuda"))
    stream = iter(loader)

    out_dir = Path(args.out_dir) / f"{args.backbone}_{args.mode}_s{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for step in range(1, args.steps + 1):
        lr = lr_schedule(step, args.steps, peak_lr, warmup=warmup)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _ in range(eff_batch):
            bx, by = next(stream)
            bx = bx.to(device, memory_format=torch.channels_last, non_blocking=True)
            by = by.to(device, memory_format=torch.channels_last, non_blocking=True)
            out = student(bx)
            if args.backbone == "poolnet":
                loss = poolnet_loss(out, by, norm_fft=True, downsample_mode="nearest")
            else:
                loss, _, _ = norm_fft_loss(out, by)
            (loss / eff_batch).backward()
            step_loss += float(loss.detach()) / eff_batch

        optimizer.step()
        ema_update(ema, student, decay=0.995)
        verify_bn_buffers(student, bn_ref)
        verify_bn_buffers(ema, bn_ref)

        if step % 100 == 0 or step == args.steps:
            print(f"[NTIRE/{args.backbone}/{args.mode}] step={step}/{args.steps} lr={lr:.2e} loss={step_loss:.5f}", flush=True)

    torch.save(ema.state_dict(), out_dir / "ema_final.pt")
    return out_dir / "ema_final.pt"


def _forward_padded(model: torch.nn.Module, x: torch.Tensor, backbone: str) -> torch.Tensor:
    h, w = x.shape[-2:]
    if backbone == "poolnet":
        # Match official PoolNet padding convention (pad by 4 even when divisible by 4).
        ph, pw = 4 - h % 4, 4 - w % 4
    else:
        ph, pw = (-h) % 8, (-w) % 8
    xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
    out = model(xp)
    if backbone == "poolnet":
        out = out[-1]
    return out[..., :h, :w].cpu()


@torch.inference_mode()
def _predict_tiled(model: torch.nn.Module, x: torch.Tensor, backbone: str, device: torch.device, tile: int = 800, overlap: int = 128) -> torch.Tensor:
    _, _, h, w = x.shape
    stride = tile - overlap
    starts_h = list(range(0, max(0, h - tile) + 1, stride))
    if starts_h[-1] != max(0, h - tile):
        starts_h.append(max(0, h - tile))
    starts_w = list(range(0, max(0, w - tile) + 1, stride))
    if starts_w[-1] != max(0, w - tile):
        starts_w.append(max(0, w - tile))

    def edge_w(n: int) -> torch.Tensor:
        idx = torch.arange(n)
        return torch.minimum(idx + 1, n - idx).clamp(max=overlap).float().div_(overlap)

    out = torch.zeros_like(x)
    norm = torch.zeros((h, w), dtype=torch.float32)
    for y0 in starts_h:
        for x0 in starts_w:
            hh, ww = min(tile, h - y0), min(tile, w - x0)
            patch = x[..., y0 : y0 + hh, x0 : x0 + ww].to(device, memory_format=torch.channels_last)
            pred = _forward_padded(model, patch, backbone)
            wgt = edge_w(hh)[:, None] * edge_w(ww)[None, :]
            out[..., y0 : y0 + hh, x0 : x0 + ww].add_(pred * wgt)
            norm[y0 : y0 + hh, x0 : x0 + ww].add_(wgt)
    return out.div_(norm).clamp(0.0, 1.0)


@torch.inference_mode()
def evaluate(args: argparse.Namespace, ckpt_paths: dict[str, Path | None], device: torch.device) -> None:
    pairs = load_manifest(args.test_manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_out = []

    for arm_name, weights_path in ckpt_paths.items():
        if args.backbone == "poolnet":
            model = load_poolnet(args.model_path, args.ckpt if weights_path is None else None, device=device)
        else:
            model = load_sfhformer(args.model_path, args.ckpt if weights_path is None else None, variant="ots", device=device)
        if weights_path is not None:
            model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
        model.eval()

        for pair in pairs:
            hazy = load_rgb(pair.hazy_path)
            gt = load_rgb(pair.gt_path)
            if args.profile == "center2048":
                h, w = hazy.shape[:2]
                hh, ww = min(2048, h), min(2048, w)
                y0, x0 = (h - hh) // 2, (w - ww) // 2
                hazy = hazy[y0 : y0 + hh, x0 : x0 + ww]
                gt = gt[y0 : y0 + hh, x0 : x0 + ww]

            x = torch.from_numpy(hazy.transpose(2, 0, 1)[None])
            if args.profile == "tiled800":
                pred_t = _predict_tiled(model, x, args.backbone, device)
            else:
                pred_t = _forward_padded(model, x.to(device, memory_format=torch.channels_last), args.backbone).clamp(0.0, 1.0)

            pred = pred_t[0].numpy().transpose(1, 2, 0)
            err = gt - pred
            mse = float(np.mean(err**2))

            h, w = gt.shape[:2]
            ph, pw = (h + 4 - h % 4, w + 4 - w % 4) if args.backbone == "poolnet" else (h, w)
            factor = max(1, round(min(ph, pw) / 256))
            pool_hw = (ph // factor, pw // factor)
            gt_t = torch.from_numpy(gt.transpose(2, 0, 1)[None])
            ssim_official = ssim_pooled_fp32(pred_t, gt_t, pool_hw=pool_hw)
            ssim_pooled = ssim_fp64(
                F.adaptive_avg_pool2d(pred_t, pool_hw)[0].numpy().transpose(1, 2, 0),
                F.adaptive_avg_pool2d(gt_t, pool_hw)[0].numpy().transpose(1, 2, 0),
            )
            ssim_native = ssim_fp64(pred, gt)

            rows_out.append({
                "profile": args.profile,
                "arm": arm_name,
                "img_id": pair.img_id,
                "psnr": psnr(mse),
                "ssim_official_pooled": ssim_official,
                "ssim_pooled_fp64": ssim_pooled,
                "ssim_native_fp64": ssim_native,
                "lf8_mse": lf8_mse(err),
            })

    summary = {}
    for arm_name in ckpt_paths:
        sub = [r for r in rows_out if r["arm"] == arm_name]
        summary[arm_name] = {
            "psnr_mean": float(np.mean([r["psnr"] for r in sub])),
            "ssim_official_pooled_mean": float(np.mean([r["ssim_official_pooled"] for r in sub])),
            "ssim_pooled_fp64_mean": float(np.mean([r["ssim_pooled_fp64"] for r in sub])),
            "ssim_native_mean": float(np.mean([r["ssim_native_fp64"] for r in sub])),
            "lf8_mse_mean": float(np.mean([r["lf8_mse"] for r in sub])),
        }

    (out_dir / f"summary_{args.profile}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / f"per_image_{args.profile}.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"Saved NTIRE {args.profile} summary to {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="NTIRE real-haze continuation and evaluation.")
    ap.add_argument("--backbone", choices=("sfhformer", "poolnet"), required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--init-ckpt", default=None, help="Optional Patch-256 EMA checkpoint for 256->800 warm-start")
    ap.add_argument("--train-manifest", required=True)
    ap.add_argument("--test-manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=("patch256", "large800", "native1600"), default="large800")
    ap.add_argument("--profile", choices=("native", "center2048", "tiled800"), default="native")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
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
