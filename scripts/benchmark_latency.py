#!/usr/bin/env python3
"""Measure batch-1 FP32 inference latency (p50/p95) and peak VRAM ratio against frozen weights."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fullview_dehaze.models import count_parameters, load_poolnet, load_sfhformer


@torch.inference_mode()
def _measure_model(
    model: torch.nn.Module,
    x: torch.Tensor,
    *,
    backbone: str,
    warmup: int,
    repeats: int,
    device: torch.device,
) -> dict[str, float]:
    def forward_once() -> None:
        if backbone == "poolnet":
            h, w = x.shape[-2:]
            ph, pw = (-h) % 4, (-w) % 4
            xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
            _ = model(xp)[-1][..., :h, :w]
        else:
            _ = model(x)

    for _ in range(warmup):
        forward_once()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        times_ms = []
        for _ in range(repeats):
            start_ev.record()
            forward_once()
            end_ev.record()
            torch.cuda.synchronize(device)
            times_ms.append(float(start_ev.elapsed_time(end_ev)))
        peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    else:
        times_ms = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            forward_once()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_mib = 0.0

    return {
        "params": int(count_parameters(model)),
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "peak_vram_mib": peak_mib,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark batch-1 inference latency and peak VRAM.")
    ap.add_argument("--backbone", choices=("sfhformer", "poolnet"), required=True)
    ap.add_argument("--variant", choices=("its", "ots"), default="its")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--frozen-ckpt", required=True)
    ap.add_argument("--adapted-ckpt", default=None)
    ap.add_argument("--height", type=int, default=456)
    ap.add_argument("--width", type=int, default=616)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    x = torch.rand(1, 3, args.height, args.width, device=device, dtype=torch.float32).to(memory_format=torch.channels_last)

    def _build(ckpt_path: str | None) -> torch.nn.Module:
        if args.backbone == "poolnet":
            return load_poolnet(args.model_path, ckpt_path or args.frozen_ckpt, device=device).to(memory_format=torch.channels_last).eval()
        m = load_sfhformer(args.model_path, ckpt_path or args.frozen_ckpt, variant=args.variant, device=device)
        return m.to(memory_format=torch.channels_last).eval()

    frozen_res = _measure_model(_build(args.frozen_ckpt), x, backbone=args.backbone, warmup=args.warmup, repeats=args.repeats, device=device)
    report: dict[str, object] = {"input_hw": [args.height, args.width], "frozen": frozen_res}
    if args.adapted_ckpt:
        m = _build(args.frozen_ckpt)
        m.load_state_dict(torch.load(args.adapted_ckpt, map_location="cpu", weights_only=True), strict=True)
        m = m.to(device, memory_format=torch.channels_last).eval()
        adapted_res = _measure_model(m, x, backbone=args.backbone, warmup=args.warmup, repeats=args.repeats, device=device)
        adapted_res["p50_ratio"] = adapted_res["p50_ms"] / max(frozen_res["p50_ms"], 1e-9)
        if frozen_res["peak_vram_mib"] > 0:
            adapted_res["vram_ratio"] = adapted_res["peak_vram_mib"] / frozen_res["peak_vram_mib"]
        report["adapted"] = adapted_res

    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
