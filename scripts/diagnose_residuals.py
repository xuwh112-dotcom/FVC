#!/usr/bin/env python3
"""Residual spectral, spatial, and affine diagnosis for frozen dehazing models."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fullview_dehaze.data import load_manifest, load_rgb
from fullview_dehaze.metrics import autocorr_lags, psnr
from fullview_dehaze.models import load_poolnet, load_sfhformer


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    x = a.ravel().astype(np.float64)
    y = b.ravel().astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    den = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
    return float(np.dot(x, y) / den) if den > 1e-20 else 0.0


def _gaussian_blur(x: np.ndarray, sigma: float = 1.2, radius: int = 4) -> np.ndarray:
    t = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(t * t) / (2.0 * sigma * sigma))
    k /= k.sum()
    xp = np.pad(x, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    tmp = sum(k[i] * xp[:, i : i + x.shape[1], :] for i in range(len(k)))
    return sum(k[i] * tmp[i : i + x.shape[0], :, :] for i in range(len(k)))


def _radial_bands(err: np.ndarray) -> dict[str, float]:
    h, w = err.shape[:2]
    f = np.fft.fft2(err.astype(np.float64), axes=(0, 1))
    r = np.sqrt(np.fft.fftfreq(h)[:, None] ** 2 + np.fft.fftfreq(w)[None, :] ** 2)
    energy = np.abs(f) ** 2
    total = float(energy.sum()) + 1e-30
    bins = {
        "dc_pct": r == 0.0,
        "low_pct": (r > 0.0) & (r <= 0.05),
        "mid_pct": (r > 0.05) & (r <= 0.20),
        "high_pct": r > 0.20,
    }
    return {k: 100.0 * float(energy[m].sum()) / total for k, m in bins.items()}


def _affine_6dof_removed_pct(pred: np.ndarray, gt: np.ndarray) -> float:
    mse_orig = float(np.mean((gt - pred) ** 2)) + 1e-30
    fitted = np.empty_like(pred, dtype=np.float64)
    for c in range(3):
        x = pred[:, :, c].ravel().astype(np.float64)
        y = gt[:, :, c].ravel().astype(np.float64)
        a_mat = np.column_stack([x, np.ones_like(x)])
        coef, _, _, _ = np.linalg.lstsq(a_mat, y, rcond=None)
        fitted[:, :, c] = coef[0] * pred[:, :, c] + coef[1]
    mse_after = float(np.mean((gt - fitted) ** 2))
    return 100.0 * max(0.0, 1.0 - mse_after / mse_orig)


def _strength_lambda_removed_pct(pred: np.ndarray, hazy: np.ndarray, gt: np.ndarray) -> float:
    err = gt - pred
    mse_orig = float(np.mean(err**2)) + 1e-30
    diff = pred - hazy
    den = float(np.mean(diff**2))
    if den <= 1e-20:
        return 0.0
    lam = float(np.mean(err * diff)) / den
    mse_after = float(np.mean((gt - (pred + lam * diff)) ** 2))
    return 100.0 * max(0.0, 1.0 - mse_after / mse_orig)


@torch.inference_mode()
def _predict_full(model: torch.nn.Module, backbone: str, x: torch.Tensor) -> np.ndarray:
    h, w = x.shape[-2:]
    div = 4 if backbone == "poolnet" else 8
    ph, pw = (-h) % div, (-w) % div
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    out = model(x)
    if backbone == "poolnet":
        out = out[-1]
    return out[..., :h, :w].clamp(0.0, 1.0)[0].cpu().numpy().transpose(1, 2, 0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Residual anatomy diagnosis on frozen dehazing checkpoints.")
    ap.add_argument("--backbone", choices=("poolnet", "sfhformer"), required=True)
    ap.add_argument("--variant", choices=("its", "ots"), default="its")
    ap.add_argument("--model-path", required=True, help="Official model directory (PoolNet) or sfhformer_haze.py path")
    ap.add_argument("--ckpt", required=True, help="Pretrained checkpoint path")
    ap.add_argument("--manifest", required=True, help="TSV manifest with img_id, scene, hazy_path, gt_path")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    if args.backbone == "poolnet":
        model = load_poolnet(args.model_path, args.ckpt, device=device).eval()
    else:
        model = load_sfhformer(args.model_path, args.ckpt, variant=args.variant, device=device).eval()

    pairs = load_manifest(args.manifest)
    rows = []
    for pair in pairs:
        hazy = load_rgb(pair.hazy_path)
        gt = load_rgb(pair.gt_path)
        x = torch.from_numpy(hazy.transpose(2, 0, 1)[None]).to(device)
        pred = _predict_full(model, args.backbone, x)
        err = gt - pred
        mse = float(np.mean(err**2))

        bands = _radial_bands(err)
        lags = autocorr_lags(err, lags=(8, 16, 32, 64))
        bright_mask = np.max(hazy, axis=2) >= (254.0 / 255.0)
        bright_share = 100.0 * float(np.square(err[bright_mask]).mean() * bright_mask.mean()) / (mse + 1e-30) if bright_mask.any() else 0.0
        hp_pred = pred - _gaussian_blur(pred)
        hp_err = err - _gaussian_blur(err)
        hp_r2 = 100.0 * (_corr(hp_pred.mean(axis=2), hp_err.mean(axis=2)) ** 2)

        row = {
            "img_id": pair.img_id,
            "scene": pair.scene,
            "mse": mse,
            "psnr": psnr(mse),
            **bands,
            **lags,
            "r_gr": _corr(err[:, :, 1], err[:, :, 0]),
            "r_br": _corr(err[:, :, 2], err[:, :, 0]),
            "r_gb": _corr(err[:, :, 1], err[:, :, 2]),
            "affine_mse_removed_pct": _affine_6dof_removed_pct(pred, gt),
            "lambda_mse_removed_pct": _strength_lambda_removed_pct(pred, hazy, gt),
            "bright_mse_share_pct": bright_share,
            "hf_coherence_r2_pct": hp_r2,
        }
        rows.append(row)

    keys = list(rows[0].keys())
    with (out_dir / "per_image.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    summary = {f"{k}_mean": float(np.mean([r[k] for r in rows])) for k in keys if k not in ("img_id", "scene")}
    summary["n_images"] = len(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved diagnosis for {len(rows)} images to {out_dir}")


if __name__ == "__main__":
    main()
