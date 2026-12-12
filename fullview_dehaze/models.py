"""Backbone loading, Eval-BN enforcement, gradient checkpointing, and EMA tracking."""

import sys
import types
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def count_parameters(model: nn.Module) -> int:
    """Return total tensor elements in model parameters."""
    return sum(p.numel() for p in model.parameters())


def load_sfhformer(
    source_path: str | Path,
    checkpoint_path: str | Path | None = None,
    *,
    variant: str = "its",
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Instantiate SFHformer from the official model file and optionally load weights.

    Args:
        source_path: Path to `sfhformer_haze.py`.
        checkpoint_path: Optional pretrained checkpoint path.
        variant: `'its'` (skips `FourierUnit.bn1`) or `'ots'` (executes `FourierUnit.bn1`).
    """
    src = Path(source_path).read_bytes().replace(b"\r\n", b"\n")
    for unused in (b"from torchstat import stat\n", b"from matplotlib import pyplot as plt\n"):
        src = src.replace(unused, b"")
    mod = types.ModuleType("sfhformer_official")
    exec(compile(src, str(source_path), "exec"), mod.__dict__)
    model = mod.sfhformer_haze()
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "module.")
        model.load_state_dict(state, strict=True)

    if variant == "its":
        # Upstream ITS path skips FourierUnit BN modules during forward.
        for m in model.modules():
            if type(m).__name__ == "FourierUnit":
                for sub in m.modules():
                    if isinstance(sub, nn.BatchNorm2d):
                        sub.requires_grad_(False)
    elif variant != "ots":
        raise ValueError(f"Unsupported SFHformer variant: {variant}")

    return model.to(device)


def load_poolnet(
    model_dir: str | Path,
    checkpoint_path: str | Path | None = None,
    *,
    variant: str = "base",
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Instantiate PoolNet from the official Image_dehazing/models directory."""
    model_dir_str = str(Path(model_dir).resolve())
    if model_dir_str not in sys.path:
        sys.path.insert(0, model_dir_str)
    from PoolNet import build_net

    model = build_net(variant)
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
    return model.to(device)


def set_eval_bn(model: nn.Module) -> None:
    """Keep all BatchNorm2d layers in eval() mode while preserving trainable affine weights."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            if not m.track_running_stats or m.running_mean is None or m.running_var is None:
                raise RuntimeError("BatchNorm2d layer is missing pretrained running statistics")
            m.eval()


def snapshot_bn_buffers(model: nn.Module) -> dict[str, torch.Tensor]:
    """Capture cloned running statistics buffers for every BatchNorm2d layer."""
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            for key, buf in m.named_buffers(recurse=False):
                out[f"{name}.{key}"] = buf.detach().clone()
    return out


def verify_bn_buffers(model: nn.Module, reference: dict[str, torch.Tensor]) -> None:
    """Assert all BatchNorm2d layers remain in eval mode with unchanged running buffers."""
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            if m.training or not m.track_running_stats:
                raise RuntimeError(f"BatchNorm2d left eval mode: {name}")
            for key, buf in m.named_buffers(recurse=False):
                if not torch.equal(buf, reference[f"{name}.{key}"]):
                    raise RuntimeError(f"BatchNorm2d running buffer modified: {name}.{key}")


def enable_gradient_checkpointing(model: nn.Module, *, module_types: tuple[str, ...] = ("OurBlock",)) -> None:
    """Wrap forward passes of selected module types with controllable non-reentrant checkpointing."""
    for m in model.modules():
        if type(m).__name__ in module_types:
            m._ckpt_enabled = True
            orig_forward = m.forward

            def wrapped(x, _orig=orig_forward, _mod=m):
                if _mod.training and getattr(_mod, "_ckpt_enabled", True) and torch.is_grad_enabled():
                    return checkpoint(_orig, x, use_reentrant=False)
                return _orig(x)

            m.forward = wrapped


def set_gradient_checkpointing_enabled(model: nn.Module, enabled: bool) -> None:
    """Enable or disable wrapped gradient checkpointing for the next forward pass."""
    for m in model.modules():
        if hasattr(m, "_ckpt_enabled"):
            m._ckpt_enabled = enabled


def enable_poolnet_checkpointing(model: nn.Module) -> None:
    """Wrap PoolNet's 6 encoder/decoder stages with non-reentrant activation checkpointing."""
    for stage in (*model.Encoder, *model.Decoder):
        orig_forward = stage.forward

        def wrapped(x, _orig=orig_forward, _stage=stage):
            if _stage.training and torch.is_grad_enabled():
                return checkpoint(_orig, x, use_reentrant=False)
            return _orig(x)

        stage.forward = wrapped


@torch.no_grad()
def ema_update(ema: nn.Module, student: nn.Module, decay: float = 0.995) -> None:
    """Update EMA parameters toward student weights while keeping buffers fixed."""
    for dst, src in zip(ema.parameters(), student.parameters()):
        if src.requires_grad:
            dst.lerp_(src, 1.0 - decay)
