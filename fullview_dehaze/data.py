"""Dataset loading, deterministic pair streaming, and resolution alignment."""

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass(frozen=True)
class ImagePair:
    img_id: str
    scene: str
    hazy_path: Path
    gt_path: Path


def load_rgb(path: str | Path) -> np.ndarray:
    """Load an image as float32 HWC RGB in [0, 1]."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def load_manifest(tsv_path: str | Path) -> list[ImagePair]:
    """Read a TSV manifest with columns img_id, scene, hazy_path, gt_path."""
    with Path(tsv_path).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return [
        ImagePair(
            img_id=r["img_id"],
            scene=r["scene"],
            hazy_path=Path(r["hazy_path"]),
            gt_path=Path(r["gt_path"]),
        )
        for r in rows
    ]


def center_crop_to_multiple(arr: np.ndarray, divisor: int) -> np.ndarray:
    """Symmetric border crop so height and width are divisible by divisor."""
    h, w = arr.shape[:2]
    nh, nw = h - (h % divisor), w - (w % divisor)
    top, left = (h - nh) // 2, (w - nw) // 2
    return arr[top : top + nh, left : left + nw]


def crop_or_full_pair(
    hazy: np.ndarray,
    gt: np.ndarray,
    target_hw: tuple[int, int] | None,
    rng: random.Random,
    *,
    random_crop: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare one paired sample with deterministic crop and horizontal flip."""
    h, w = hazy.shape[:2]
    if target_hw is None:
        th, tw = h, w
    else:
        th, tw = target_hw
    if random_crop:
        top = rng.randrange(h - th + 1)
        left = rng.randrange(w - tw + 1)
    else:
        top = (h - th) // 2
        left = (w - tw) // 2
    flip = -1 if rng.random() < 0.5 else 1
    hx = hazy[top : top + th, left : left + tw][:, ::flip].transpose(2, 0, 1).copy()
    gy = gt[top : top + th, left : left + tw][:, ::flip].transpose(2, 0, 1).copy()
    return torch.from_numpy(hx), torch.from_numpy(gy)


def build_mix50_batches(
    items: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Group 8 streamed Mix-50% samples into 2x2 crop micro-batches and 1x4 full-view micro-batches."""
    if len(items) != 8:
        raise ValueError(f"Mix-50% expects 8 streamed samples per update, got {len(items)}")
    norm_items = [
        (x.unsqueeze(0) if x.ndim == 3 else x, y.unsqueeze(0) if y.ndim == 3 else y)
        for x, y in items
    ]
    return [
        (torch.cat([norm_items[0][0], norm_items[1][0]], dim=0), torch.cat([norm_items[0][1], norm_items[1][1]], dim=0)),
        (torch.cat([norm_items[2][0], norm_items[3][0]], dim=0), torch.cat([norm_items[2][1], norm_items[3][1]], dim=0)),
        *norm_items[4:8],
    ]


class ContinuationDataset(Dataset):
    """Deterministic sample stream supporting Patch-256, Full-View, and Mix-50%."""

    def __init__(
        self,
        pairs: list[ImagePair],
        *,
        mode: str,
        steps: int,
        effective_batch: int = 8,
        full_hw: tuple[int, int] | None = (456, 616),
        crop_size: int = 256,
        seed: int = 42,
        div_align: int = 8,
        random_full_crop: bool = False,
    ) -> None:
        if mode not in ("patch256", "fullview", "mix50"):
            raise ValueError(f"Unknown mode: {mode}")
        self.pairs = pairs
        self.mode = mode
        self.full_hw = full_hw
        self.crop_size = crop_size
        self.div_align = div_align
        self.random_full_crop = random_full_crop
        self.effective_batch = effective_batch
        n_total = steps * effective_batch

        np_rng = np.random.default_rng(seed)
        indices: list[int] = []
        while len(indices) < n_total:
            perm = np_rng.permutation(len(pairs)).tolist()
            indices.extend(perm)
        self.indices = indices[:n_total]
        self.seed = seed

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self.pairs[self.indices[idx]]
        hazy = load_rgb(pair.hazy_path)
        gt = load_rgb(pair.gt_path)
        rng = random.Random(self.seed * 100_000 + idx)

        if self.mode == "patch256":
            return crop_or_full_pair(hazy, gt, (self.crop_size, self.crop_size), rng, random_crop=True)

        if self.mode == "mix50":
            pos_in_step = idx % self.effective_batch
            if pos_in_step < self.effective_batch // 2:
                return crop_or_full_pair(hazy, gt, (self.crop_size, self.crop_size), rng, random_crop=True)

        if self.full_hw is None:
            hazy = center_crop_to_multiple(hazy, self.div_align)
            gt = center_crop_to_multiple(gt, self.div_align)
            return crop_or_full_pair(hazy, gt, None, rng, random_crop=False)
        return crop_or_full_pair(hazy, gt, self.full_hw, rng, random_crop=self.random_full_crop)
