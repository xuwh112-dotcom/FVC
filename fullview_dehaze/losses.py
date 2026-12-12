"""Spatial L1 and size-calibrated Fourier losses for single-scale and multi-scale dehazing."""

import torch
import torch.nn.functional as F


def _fft_l1(pred: torch.Tensor, target: torch.Tensor, norm: str) -> torch.Tensor:
    diff = torch.fft.fft2(pred - target, norm=norm)
    return torch.view_as_real(diff).abs().mean()


def raw_fft_loss(pred: torch.Tensor, target: torch.Tensor, fft_weight: float = 0.1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute original L1 + lambda_f * L1_FFT using backward-normalized DFT."""
    l1 = F.l1_loss(pred, target)
    fft = _fft_l1(pred, target, norm="backward") if fft_weight else pred.new_zeros(())
    return l1 + fft_weight * fft, l1.detach(), fft.detach()


def norm_fft_loss(pred: torch.Tensor, target: torch.Tensor, fft_weight: float = 0.1, ref_size: int = 256) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute size-calibrated L1 + lambda_f * ref_size * L1_FFT_ortho.

    Reduces identically to raw_fft_loss at (ref_size, ref_size) while keeping the
    expected spectral gradient scale invariant to input resolution.
    """
    l1 = F.l1_loss(pred, target)
    fft = (_fft_l1(pred, target, norm="ortho") * ref_size) if fft_weight else pred.new_zeros(())
    return l1 + fft_weight * fft, l1.detach(), fft.detach()


def poolnet_loss(
    outputs: tuple[torch.Tensor, ...],
    target: torch.Tensor,
    *,
    norm_fft: bool = False,
    fft_weight: float = 0.1,
    downsample_mode: str = "bilinear",
    ref_size: int = 256,
) -> torch.Tensor:
    """Sum single-scale loss across PoolNet-B's [0.25x, 0.5x, 1.0x] outputs with unit weight."""
    if len(outputs) != 3:
        raise ValueError(f"Expected 3 PoolNet outputs, got {len(outputs)}")
    interp_kw = {"align_corners": False} if downsample_mode == "bilinear" else {}
    targets = (
        F.interpolate(target, scale_factor=0.25, mode=downsample_mode, **interp_kw),
        F.interpolate(target, scale_factor=0.5, mode=downsample_mode, **interp_kw),
        target,
    )
    loss_fn = norm_fft_loss if norm_fft else raw_fft_loss
    total = target.new_zeros(())
    for pred, gt in zip(outputs, targets):
        if pred.shape != gt.shape:
            raise ValueError(f"Output shape {tuple(pred.shape)} mismatches target {tuple(gt.shape)}")
        kwargs = {"fft_weight": fft_weight, "ref_size": ref_size} if norm_fft else {"fft_weight": fft_weight}
        scale_loss, _, _ = loss_fn(pred, gt, **kwargs)
        total = total + scale_loss
    return total
