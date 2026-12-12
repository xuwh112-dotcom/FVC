#!/usr/bin/env python3
"""Paired LPIPS (AlexNet, FP32) of adapted vs. frozen weights on the PSNR/SSIM scoring regions."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fullview_dehaze.data import center_crop_to_multiple, load_manifest, load_rgb
from fullview_dehaze.metrics import paired_comparison, psnr
from fullview_dehaze.models import load_poolnet, load_sfhformer
from fullview_dehaze.perceptual import LPIPSScorer


def _to_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)


@torch.inference_mode()
def _predict(model: torch.nn.Module, x: torch.Tensor, backbone: str) -> torch.Tensor:
    if backbone == "poolnet":
        h, w = x.shape[-2:]
        ph, pw = (-h) % 4, (-w) % 4
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        return model(xp)[-1][..., :h, :w]
    return model(x)


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired LPIPS comparison with scene-clustered bootstrap CIs.")
    ap.add_argument("--backbone", choices=("sfhformer", "poolnet"), required=True)
    ap.add_argument("--variant", choices=("its", "ots"), default="its")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--frozen-ckpt", required=True)
    ap.add_argument("--adapted-ckpt", required=True, help="State dict saved by the training scripts (EMA).")
    ap.add_argument("--reference-ckpt", default=None, help="Optional equal-update Patch-256 state dict.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)

    def build(state_path: str | None) -> torch.nn.Module:
        if args.backbone == "poolnet":
            model = load_poolnet(args.model_path, args.frozen_ckpt, device="cpu")
        else:
            model = load_sfhformer(args.model_path, args.frozen_ckpt, variant=args.variant, device="cpu")
        if state_path:
            payload = torch.load(state_path, map_location="cpu", weights_only=True)
            model.load_state_dict(payload.get("state_dict", payload) if isinstance(payload, dict) else payload, strict=True)
        return model.to(device).eval()

    models = {"frozen": build(None), "adapted": build(args.adapted_ckpt)}
    if args.reference_ckpt:
        models["reference"] = build(args.reference_ckpt)

    scorer = LPIPSScorer(device)
    pairs = load_manifest(args.manifest)
    rows: dict[str, list[tuple[float, float]]] = {k: [] for k in models}
    for pair in pairs:
        hazy, gt = load_rgb(pair.hazy_path), load_rgb(pair.gt_path)
        if args.backbone == "sfhformer":
            hazy, gt = center_crop_to_multiple(hazy, 8), center_crop_to_multiple(gt, 8)
        x, y = _to_tensor(hazy, device), _to_tensor(gt, device)
        for name, model in models.items():
            pred = _predict(model, x, args.backbone).clamp(0.0, 1.0)
            mse = float(((pred.double() - y.double()) ** 2).mean())
            rows[name].append((psnr(mse), scorer(pred, y)))

    scenes = [p.scene for p in pairs]
    report: dict[str, object] = {
        "n_images": len(pairs),
        "n_scenes": len(set(scenes)),
        "mean_psnr": {k: float(np.mean([r[0] for r in v])) for k, v in rows.items()},
        "mean_lpips": {k: float(np.mean([r[1] for r in v])) for k, v in rows.items()},
    }
    lp = {k: [r[1] for r in v] for k, v in rows.items()}
    comparisons = {"adapted_vs_frozen": paired_comparison(lp["adapted"], lp["frozen"], scenes, draws=args.draws, seed=args.seed)}
    if "reference" in lp:
        comparisons["adapted_vs_reference"] = paired_comparison(lp["adapted"], lp["reference"], scenes, draws=args.draws, seed=args.seed)
    for c in comparisons.values():
        c["images_improved"], c["images_worsened"] = c["losses"], c["wins"]
    report["lpips_delta_lower_is_better"] = comparisons

    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
