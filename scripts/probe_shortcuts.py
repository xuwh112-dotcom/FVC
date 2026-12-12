#!/usr/bin/env python3
"""Zero-parameter inference-time shortcut probes: TLC, local-window FFT, sliding-window tiling, and central-ROI shift."""

import argparse
import csv
import json
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fullview_dehaze.data import load_manifest, load_rgb
from fullview_dehaze.metrics import agg_psnr, psnr, scene_bootstrap_ci
from fullview_dehaze.models import load_poolnet, load_sfhformer


def _valid_reduce(x: torch.Tensor, k: int, axis: int, maximum: bool) -> torch.Tensor:
    if k == 1:
        return x
    n = x.size(axis)
    if k == n:
        return x.amax(axis, keepdim=True) if maximum else x.mean(axis, keepdim=True, dtype=torch.float64)
    if not maximum:
        cs = x.cumsum(axis, dtype=torch.float64)
        tails = cs.narrow(axis, k, n - k) - cs.narrow(axis, 0, n - k)
        return torch.cat((cs.narrow(axis, k - 1, 1), tails), dim=axis) / k
    span = 1
    while span < k:
        shift = min(span, k - span)
        m = x.size(axis) - shift
        x = torch.maximum(x.narrow(axis, 0, m), x.narrow(axis, shift, m))
        span += shift
    return x


def _local_pool(orig, x: torch.Tensor, size: int, axes: tuple[int, ...], maximum: bool = False) -> torch.Tensor:
    h, w = x.shape[-2:]
    if all(x.size(ax) <= size for ax in axes):
        return orig(x)
    y = x
    pad = [0, 0, 0, 0]
    for ax in axes:
        n = x.size(ax)
        k = min(n, size)
        y = _valid_reduce(y, k, ax, maximum)
        if k < n:
            idx = 0 if ax == -1 else 2
            pad[idx : idx + 2] = [(k - 1) // 2, k // 2]
    if any(pad):
        y = F.pad(y.to(x.dtype), pad, mode="replicate")
    return y.to(x.dtype)


@lru_cache(maxsize=32)
def _overlap_plan(h: int, w: int, kh: int, kw: int, hop: int, device: torch.device, dtype: torch.dtype):
    starts_h = tuple(range(0, h - kh, hop)) + (h - kh,)
    starts_w = tuple(range(0, w - kw, hop)) + (w - kw,)
    positions = tuple((i, j) for i in starts_h for j in starts_w)
    wy = torch.hann_window(kh + 2, periodic=False, device=device, dtype=dtype)[1:-1]
    wx = torch.hann_window(kw + 2, periodic=False, device=device, dtype=dtype)[1:-1]
    weight = wy[:, None] * wx[None, :]
    den = torch.zeros((h, w), device=device, dtype=dtype)
    for i, j in positions:
        den[i : i + kh, j : j + kw].add_(weight)
    weights = tuple(weight / den[i : i + kh, j : j + kw] for i, j in positions)
    return positions, weights


def _overlap_apply(forward, x: torch.Tensor, size: int, hop: int, batch: int = 8) -> torch.Tensor:
    h, w = x.shape[-2:]
    kh, kw = min(size, h), min(size, w)
    if (h, w) == (kh, kw):
        return forward(x)
    positions, weights = _overlap_plan(h, w, kh, kw, min(hop, kh), x.device, x.dtype)
    out = None
    for start in range(0, len(positions), batch):
        sites = positions[start : start + batch]
        tiles = torch.cat([x[..., i : i + kh, j : j + kw] for i, j in sites], dim=0)
        y = forward(tiles)
        if out is None:
            out = y.new_zeros((1, y.shape[1], h, w))
        for tile, (i, j), wgt in zip(y.split(1), sites, weights[start : start + batch]):
            out[..., i : i + kh, j : j + kw].addcmul_(tile, wgt)
    return out


@contextmanager
def _patched(patches):
    for mod, _, fn in patches:
        mod.forward = fn
    try:
        yield
    finally:
        for mod, orig, _ in patches:
            mod.forward = orig


def _sfh_patches(model: nn.Module, crop: int = 256, fft_batch: int = 8):
    stages = ((1, 1), (2, 2), (3, 4), (8, 2), (9, 1))
    tlc, local_fft = [], []
    for stage_idx, stride in stages:
        layer = getattr(model, f"layer{stage_idx}")
        size = crop // stride
        for block in layer.blocks:
            pool = block.mixer.ca[0]
            unit = block.mixer.mixer_gloal.FFC
            orig_p = pool.forward
            tlc.append((pool, orig_p, lambda x, o=orig_p, s=size: _local_pool(o, x, s, (-1, -2))))
            orig_u = unit.forward
            local_fft.append((unit, orig_u, lambda x, o=orig_u, s=size: _overlap_apply(o, x, s, s // 2, fft_batch)))
    return tlc, local_fft


def _poolnet_tlc_patches(model: nn.Module, crop: int = 256):
    branches = (
        ("gap.gap", (-1, -2), False),
        ("globa_horizontal_avg.gap", (-1,), False),
        ("globa_vertical_avg.gap", (-2,), False),
        ("global_horizontal_max.mp", (-1,), True),
        ("global_vertial_max.mp", (-2,), True),
    )
    patches = []
    for name, strides in (("Encoder", (1, 2, 4)), ("Decoder", (4, 2, 1))):
        for idx, stride in enumerate(strides):
            avgmax = getattr(model, name)[idx].layers[-1].main[1]
            size = crop // stride
            for path, axes, maximum in branches:
                mod = avgmax.get_submodule(path)
                orig = mod.forward
                patches.append((mod, orig, lambda x, o=orig, s=size, ax=axes, mx=maximum: _local_pool(o, x, s, ax, mx)))
    return patches


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate TLC, local FFT, tiling, and central-ROI shifts.")
    ap.add_argument("--backbone", choices=("sfhformer", "poolnet"), required=True)
    ap.add_argument("--variant", choices=("its", "ots"), default="its")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--roi-size", type=int, default=128, help="Central ROI size for crop vs full comparison")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    pairs = load_manifest(args.manifest)

    if args.backbone == "sfhformer":
        model = load_sfhformer(args.model_path, args.ckpt, variant=args.variant, device=device).eval()
        tlc, local_fft = _sfh_patches(model)
        div = 8

        def run_native(x):
            h, w = x.shape[-2:]
            ph, pw = (-h) % div, (-w) % div
            xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
            return model(xp)[..., :h, :w]

        arms = {
            "native": run_native,
            "tlc": lambda x: _with(tlc, run_native, x),
            "local_fft": lambda x: _with(local_fft, run_native, x),
            "tile256": lambda x: _overlap_apply(run_native, x, 256, 128),
        }
    else:
        model = load_poolnet(args.model_path, args.ckpt, device=device).eval()
        tlc = _poolnet_tlc_patches(model)

        def run_native(x):
            h, w = x.shape[-2:]
            ph, pw = (-h) % 4, (-w) % 4
            xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
            return model(xp)[-1][..., :h, :w]

        arms = {
            "native": run_native,
            "tlc": lambda x: _with(tlc, run_native, x),
            "tile256": lambda x: _overlap_apply(run_native, x, 256, 128),
        }

    scores: dict[str, list[float]] = {k: [] for k in arms}
    mses: dict[str, list[float]] = {k: [] for k in arms}
    roi_crop_psnr, roi_full_psnr, scenes = [], [], []

    for pair in pairs:
        hazy = load_rgb(pair.hazy_path)
        gt = load_rgb(pair.gt_path)
        x = torch.from_numpy(hazy.transpose(2, 0, 1)[None]).to(device)
        scenes.append(pair.scene)

        for name, fn in arms.items():
            pred = fn(x).clamp(0.0, 1.0)[0].cpu().numpy().transpose(1, 2, 0)
            mse = float(np.mean((gt - pred) ** 2))
            mses[name].append(mse)
            scores[name].append(psnr(mse))

        h, w = hazy.shape[:2]
        if h >= 256 and w >= 256:
            cy, cx = (h - 256) // 2, (w - 256) // 2
            crop_out = run_native(x[..., cy : cy + 256, cx : cx + 256]).clamp(0.0, 1.0)[0].cpu().numpy().transpose(1, 2, 0)
            full_out = run_native(x).clamp(0.0, 1.0)[0].cpu().numpy().transpose(1, 2, 0)
            ry, rx = (h - args.roi_size) // 2, (w - args.roi_size) // 2
            rcy, rcx = (256 - args.roi_size) // 2, (256 - args.roi_size) // 2
            gt_roi = gt[ry : ry + args.roi_size, rx : rx + args.roi_size]
            roi_crop_psnr.append(psnr(float(np.mean((gt_roi - crop_out[rcy : rcy + args.roi_size, rcx : rcx + args.roi_size]) ** 2))))
            roi_full_psnr.append(psnr(float(np.mean((gt_roi - full_out[ry : ry + args.roi_size, rx : rx + args.roi_size]) ** 2))))

    summary = {}
    for name in arms:
        d, lo, hi = scene_bootstrap_ci(np.array(scores[name]) - np.array(scores["native"]), scenes)
        summary[name] = {
            "mean_psnr": float(np.mean(scores[name])),
            "agg_psnr": agg_psnr(mses[name]),
            "delta_vs_native": [d, lo, hi],
        }
    if roi_crop_psnr:
        summary["central_roi_crop_minus_full"] = float(np.mean(roi_crop_psnr) - np.mean(roi_full_psnr))

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "per_image.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["img_id", "scene", *arms.keys()])
        for i, pair in enumerate(pairs):
            writer.writerow([pair.img_id, pair.scene, *(f"{scores[k][i]:.6f}" for k in arms)])
    print(f"Saved shortcut probes to {out_dir}")


def _with(patches, fn, x):
    with _patched(patches):
        return fn(x)


if __name__ == "__main__":
    main()
