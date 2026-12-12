#!/usr/bin/env python3
"""Build scene-disjoint TSV manifests for RESIDE (ITS/SOTS/de-leaked OTS) and NTIRE datasets."""

import argparse
import csv
import hashlib
import random
from pathlib import Path

from PIL import Image


def _write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["img_id", "scene", "hazy_path", "gt_path"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _rgb_sha256(path: Path) -> str:
    with Image.open(path) as im:
        return hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()


def _index_paired(hazy_dir: Path, gt_dir: Path, *, gt_by_scene: bool) -> list[dict[str, str]]:
    gt_map = {p.stem: p for p in sorted(gt_dir.iterdir()) if p.is_file()}
    rows = []
    for hp in sorted(hazy_dir.iterdir()):
        if not hp.is_file():
            continue
        scene = hp.stem.split("_")[0]
        gp = gt_map.get(scene) if gt_by_scene else gt_map.get(hp.stem)
        if gp is None:
            continue
        rows.append({"img_id": hp.stem, "scene": scene, "hazy_path": str(hp.resolve()), "gt_path": str(gp.resolve())})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Create train/val/test TSV manifests with leakage checks.")
    ap.add_argument("--task", choices=("reside-its", "reside-ots", "ntire"), required=True)
    ap.add_argument("--hazy-dir", type=Path, required=True)
    ap.add_argument("--gt-dir", type=Path, required=True)
    ap.add_argument("--out-train", type=Path, required=True)
    ap.add_argument("--out-val", type=Path, default=None)
    ap.add_argument("--val-scenes", type=int, default=20)
    ap.add_argument("--exclude-gt-dir", type=Path, default=None, help="Optional test GT dir for exact pixel de-leaking (e.g., SOTS-Outdoor).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = _index_paired(args.hazy_dir, args.gt_dir, gt_by_scene=(args.task != "ntire"))
    if args.exclude_gt_dir is not None:
        excluded_hashes = {_rgb_sha256(p) for p in args.exclude_gt_dir.iterdir() if p.is_file()}
        leaked_scenes = {r["scene"] for r in rows if _rgb_sha256(Path(r["gt_path"])) in excluded_hashes}
        rows = [r for r in rows if r["scene"] not in leaked_scenes]

    scenes = sorted({r["scene"] for r in rows})
    if args.out_val is not None:
        rng = random.Random(args.seed)
        val_set = set(rng.sample(scenes, min(args.val_scenes, len(scenes))))
        train_rows = [r for r in rows if r["scene"] not in val_set]
        val_rows = [r for r in rows if r["scene"] in val_set]
        if {r["scene"] for r in train_rows} & {r["scene"] for r in val_rows}:
            raise RuntimeError("Train/validation scene overlap detected")
        _write_tsv(args.out_train, train_rows)
        _write_tsv(args.out_val, val_rows)
        print(f"Wrote {len(train_rows)} train and {len(val_rows)} val rows (overlap_scenes=0)")
    else:
        _write_tsv(args.out_train, rows)
        print(f"Wrote {len(rows)} manifest rows")


if __name__ == "__main__":
    main()
