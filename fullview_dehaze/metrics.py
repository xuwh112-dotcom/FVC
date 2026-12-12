"""Evaluation metrics, spectral/spatial residual statistics, and scene-clustered bootstrap CIs."""

import math
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def psnr(mse: float) -> float:
    """Convert mean squared error to PSNR in dB."""
    return -10.0 * math.log10(max(float(mse), 1e-30))


def agg_psnr(mses: Sequence[float]) -> float:
    """Pixel-aggregated PSNR: -10 * log10(mean image MSE)."""
    return psnr(float(np.mean(mses)))


def sots_pool_grid(h: int, w: int) -> tuple[int, int]:
    """Compute PoolNet's 2x-pooled SSIM grid by rounding dimensions up by stride 4."""
    aligned_h, aligned_w = (h + 4) // 4 * 4, (w + 4) // 4 * 4
    factor = max(1, round(min(aligned_h, aligned_w) / 256))
    return aligned_h // factor, aligned_w // factor


def ssim_fp64(pred: np.ndarray, gt: np.ndarray) -> float:
    """Compute FP64 11x11 Gaussian SSIM (sigma=1.5, valid convolution) on HWC [0, 1] arrays."""
    a = np.asarray(pred, dtype=np.float64)
    b = np.asarray(gt, dtype=np.float64)
    if a.shape != b.shape or min(a.shape[:2]) < 11:
        raise ValueError(f"Invalid shapes for SSIM: {a.shape} vs {b.shape}")

    g = np.exp(-0.5 * (np.arange(-5, 6, dtype=np.float64) / 1.5) ** 2)
    g /= g.sum()

    def blur(x: np.ndarray) -> np.ndarray:
        h_win = np.lib.stride_tricks.sliding_window_view(x, 11, axis=0)
        v_conv = np.einsum("...k,k->...", h_win, g, optimize=False)
        w_win = np.lib.stride_tricks.sliding_window_view(v_conv, 11, axis=1)
        return np.einsum("...k,k->...", w_win, g, optimize=False)

    ma, mb = blur(a), blur(b)
    va = np.maximum(blur(a * a) - ma * ma, 0.0)
    vb = np.maximum(blur(b * b) - mb * mb, 0.0)
    cov = blur(a * b) - ma * mb
    c1, c2 = 0.01**2, 0.03**2
    score = float(np.mean(((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))))
    if not (math.isfinite(score) and score <= 1.0 + 1e-12):
        raise AssertionError(f"Non-finite or out-of-range SSIM: {score}")
    return min(1.0, score)


def ssim_pooled_fp32(
    pred_bchw: torch.Tensor,
    gt_bchw: torch.Tensor,
    *,
    pool_hw: tuple[int, int] | None = None,
) -> float:
    """Compute official pooled FP32 11x11 Gaussian SSIM (sigma=1.5, valid convolution)."""
    a = F.adaptive_avg_pool2d(pred_bchw.to(torch.float32), pool_hw) if pool_hw else pred_bchw.to(torch.float32)
    b = F.adaptive_avg_pool2d(gt_bchw.to(torch.float32), pool_hw) if pool_hw else gt_bchw.to(torch.float32)
    g = torch.arange(11, dtype=torch.float32, device=a.device) - 5.0
    g = torch.exp(-(g * g) / (2.0 * 1.5**2))
    g = g / g.sum()
    v = g.view(1, 1, 11, 1).expand(3, 1, 11, 1).contiguous()
    h = v.transpose(2, 3).contiguous()

    def gauss(t: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.conv2d(t, v, groups=3), h, groups=3)

    c1, c2 = 0.01**2, 0.03**2
    total, count = 0.0, 0
    for i in range(0, a.shape[-2] - 10, 128):
        j = min(i + 128, a.shape[-2] - 10)
        sa, sb = a[..., i : j + 10, :], b[..., i : j + 10, :]
        m, n = gauss(sa), gauss(sb)
        mm, nn_, mn = m * m, n * n, m * n
        cs = (2.0 * (gauss(sa * sb) - mn) + c2) / (gauss(sa * sa) - mm + gauss(sb * sb) - nn_ + c2)
        z = ((2.0 * mn + c1) / (mm + nn_ + c1)) * cs
        total += float(z.sum(dtype=torch.float64).item())
        count += z.numel()
    return total / max(1, count)


def low_band_mse(err: np.ndarray, radius: float = 0.05, include_dc: bool = True) -> float:
    """Parseval MSE within radial frequency r <= radius (cycles/pixel) on an HWC residual."""
    h, w, c = err.shape
    r2 = np.fft.fftfreq(h)[:, None] ** 2 + np.fft.rfftfreq(w)[None, :] ** 2
    mask = (r2 <= radius**2) if include_dc else ((r2 > 0.0) & (r2 <= radius**2))
    weights = np.full(w // 2 + 1, 2.0, dtype=np.float64)
    weights[0] = 1.0
    if w % 2 == 0:
        weights[-1] = 1.0
    spec = np.fft.rfft2(err.astype(np.float64), axes=(0, 1), norm="ortho")
    power = np.abs(spec[mask]) ** 2
    return float(np.sum(power * np.broadcast_to(weights, mask.shape)[mask, None]) / (h * w * c))


def lf8_mse(err: np.ndarray) -> float:
    """Low-frequency MSE computed by 8x8 block averaging and bilinear upsampling of HWC error."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(err.transpose(2, 0, 1)[None]).to(torch.float64)
    pooled = F.avg_pool2d(t, kernel_size=8, ceil_mode=True)
    up = F.interpolate(pooled, size=t.shape[-2:], mode="bilinear", align_corners=False)
    return float(up.square().mean().item())


def autocorr_lags(err: np.ndarray, lags: Iterable[int] = (32, 64)) -> dict[str, float]:
    """Unwrapped horizontal and vertical Pearson autocorrelation of luminance residuals."""
    lum = err.astype(np.float64) @ np.array([0.299, 0.587, 0.114], dtype=np.float64)
    out = {}
    for axis in ("h", "v"):
        for lag in lags:
            a, b = (lum[:, :-lag], lum[:, lag:]) if axis == "h" else (lum[:-lag, :], lum[lag:, :])
            a_c, b_c = a - a.mean(), b - b.mean()
            den = math.sqrt(float(np.square(a_c).sum() * np.square(b_c).sum()))
            out[f"autocorr_{axis}_lag{lag}"] = float((a_c * b_c).sum() / den) if den > 1e-20 else 0.0
    return out


def scene_bootstrap_ci(
    deltas: Sequence[float],
    scene_ids: Sequence[str],
    draws: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired scene-clustered percentile bootstrap 95% CI for per-image deltas."""
    by_scene: dict[str, list[float]] = {}
    for d, s in zip(deltas, scene_ids):
        by_scene.setdefault(s, []).append(float(d))
    clusters = [np.asarray(v, dtype=np.float64) for v in by_scene.values()]
    n_clusters = len(clusters)
    if n_clusters == 0:
        raise ValueError("No scenes provided for bootstrap CI")
    point = float(np.mean(deltas))
    rng = np.random.default_rng(seed)
    boot = np.empty(draws, dtype=np.float64)
    sums = np.array([c.sum() for c in clusters], dtype=np.float64)
    counts = np.array([len(c) for c in clusters], dtype=np.float64)
    for i in range(draws):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        boot[i] = sums[idx].sum() / counts[idx].sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point, float(lo), float(hi)


def paired_comparison(
    lhs: Sequence[float],
    rhs: Sequence[float],
    scene_ids: Sequence[str],
    *,
    draws: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    """Compute paired mean delta, 95% scene-clustered CI, and win/loss counts."""
    a = np.asarray(lhs, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    deltas = a - b
    mean_d, lo, hi = scene_bootstrap_ci(deltas.tolist(), scene_ids, draws=draws, seed=seed)
    return {
        "mean_delta": mean_d,
        "ci95": [lo, hi],
        "wins": int(np.sum(deltas > 0.0)),
        "losses": int(np.sum(deltas < 0.0)),
        "ties": int(np.sum(deltas == 0.0)),
    }
