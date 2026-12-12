#!/usr/bin/env python3
"""Compute paired scene-clustered comparisons, W/L counts, and multi-seed summary statistics."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fullview_dehaze.metrics import agg_psnr, paired_comparison


def _load_arm_rows(tsv_paths: list[str], arm_filter: str | None = None) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for p in tsv_paths:
        with Path(p).open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if arm_filter and r.get("arm") != arm_filter:
                    continue
                rows[r["img_id"]] = r
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired endpoint comparison and multi-seed aggregation.")
    ap.add_argument("--lhs-tsv", nargs="+", required=True, help="Primary arm per_image.tsv file(s); multiple inputs aggregate across seeds.")
    ap.add_argument("--lhs-arm", default=None)
    ap.add_argument("--rhs-tsv", nargs="+", required=True, help="Baseline arm per_image.tsv file(s).")
    ap.add_argument("--rhs-arm", default=None)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rhs_rows = _load_arm_rows(args.rhs_tsv, args.rhs_arm)
    seed_runs = [_load_arm_rows([p], args.lhs_arm) for p in args.lhs_tsv]
    ids = sorted(set(rhs_rows).intersection(*(set(sr) for sr in seed_runs)))
    if not ids:
        raise ValueError("No overlapping img_id entries between lhs and rhs TSV files")

    scenes = [rhs_rows[i].get("scene", i) for i in ids]
    rhs_psnr = [float(rhs_rows[i]["psnr"]) for i in ids]
    per_img_lhs = np.mean([[float(sr[i]["psnr"]) for i in ids] for sr in seed_runs], axis=0)
    stats = paired_comparison(per_img_lhs.tolist(), rhs_psnr, scenes, draws=args.draws, seed=args.seed)

    seed_means = [float(np.mean([float(sr[i]["psnr"]) for i in ids])) for sr in seed_runs]
    seed_aggs = [agg_psnr([float(sr[i]["mse"]) for i in ids]) for sr in seed_runs if "mse" in sr[ids[0]]]
    out = {
        "n_images": len(ids),
        "n_scenes": len(set(scenes)),
        "n_seeds": len(seed_runs),
        "lhs_mean_psnr": float(np.mean(seed_means)),
        "lhs_seed_sd_psnr": float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0,
        **stats,
    }
    if seed_aggs:
        out["lhs_agg_psnr"] = float(np.mean(seed_aggs))
        out["lhs_seed_sd_agg_psnr"] = float(np.std(seed_aggs, ddof=1)) if len(seed_aggs) > 1 else 0.0

    text = json.dumps(out, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
