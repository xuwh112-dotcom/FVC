"""Paired perceptual scoring (LPIPS-AlexNet) on the tensors used for PSNR/SSIM."""

import torch


class LPIPSScorer:
    """LPIPS-AlexNet (v0.1) distance in strict FP32; lower is better.

    Inputs are NCHW tensors in [0, 1]; the prediction is clipped exactly as for PSNR.
    Requires the optional `lpips` package (`pip install lpips`).
    """

    def __init__(self, device: str | torch.device = "cpu", net: str = "alex") -> None:
        try:
            import lpips
        except ImportError as exc:
            raise ImportError("LPIPS scoring requires the optional dependency: pip install lpips") from exc
        self.device = torch.device(device)
        self.model = lpips.LPIPS(net=net, version="0.1", verbose=False).to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, pred: torch.Tensor, gt: torch.Tensor) -> float:
        pred = pred.detach().to(self.device, torch.float32).clamp(0.0, 1.0)
        gt = gt.detach().to(self.device, torch.float32)
        if pred.shape != gt.shape:
            raise ValueError(f"Shape mismatch for LPIPS: {tuple(pred.shape)} vs {tuple(gt.shape)}")
        return float(self.model(pred, gt, normalize=True).mean())
