"""CPU unit tests for losses, metrics, Eval-BN invariants, and deterministic data streaming."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fullview_dehaze.data import ContinuationDataset, ImagePair, build_mix50_batches
from fullview_dehaze.losses import norm_fft_loss, poolnet_loss, raw_fft_loss
from fullview_dehaze.metrics import (
    agg_psnr,
    autocorr_lags,
    lf8_mse,
    low_band_mse,
    paired_comparison,
    psnr,
    scene_bootstrap_ci,
    sots_pool_grid,
    ssim_fp64,
    ssim_pooled_fp32,
)
from fullview_dehaze.models import (
    ema_update,
    enable_gradient_checkpointing,
    set_eval_bn,
    set_gradient_checkpointing_enabled,
    snapshot_bn_buffers,
    verify_bn_buffers,
)


class OurBlock(nn.Module):
    def __init__(self, c: int = 8) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.bn(self.conv(x))


class TestCore(unittest.TestCase):
    def test_norm_fft_matches_raw_at_256(self) -> None:
        torch.manual_seed(0)
        pred = torch.rand(1, 3, 256, 256)
        gt = torch.rand(1, 3, 256, 256)
        l_raw, l1_r, fft_r = raw_fft_loss(pred, gt)
        l_norm, l1_n, fft_n = norm_fft_loss(pred, gt)
        self.assertTrue(torch.allclose(l1_r, l1_n, atol=1e-7))
        self.assertTrue(torch.allclose(fft_r, fft_n, atol=1e-5))
        self.assertTrue(torch.allclose(l_raw, l_norm, atol=1e-5))

    def test_poolnet_multiscale_loss(self) -> None:
        torch.manual_seed(1)
        gt = torch.rand(1, 3, 64, 64)
        outs = (
            torch.rand(1, 3, 16, 16, requires_grad=True),
            torch.rand(1, 3, 32, 32, requires_grad=True),
            torch.rand(1, 3, 64, 64, requires_grad=True),
        )
        loss = poolnet_loss(outs, gt, norm_fft=True, downsample_mode="nearest")
        loss.backward()
        self.assertTrue(all(o.grad is not None and torch.isfinite(o.grad).all() for o in outs))

    def test_ssim_and_spectral_metrics(self) -> None:
        rng = np.random.default_rng(42)
        gt = rng.uniform(0.3, 0.7, (128, 128, 3)).astype(np.float32)
        noise = rng.normal(size=gt.shape).astype(np.float32)
        pred = gt + noise * (10.0 ** (-53.0 / 20.0) / np.sqrt(np.mean(noise**2)))
        score = ssim_fp64(pred, gt)
        self.assertGreater(score, 0.99)
        self.assertLessEqual(score, 1.0)
        self.assertAlmostEqual(ssim_fp64(gt, gt), 1.0, places=12)

        gt_t = torch.from_numpy(gt.transpose(2, 0, 1)[None])
        pred_t = torch.from_numpy(pred.transpose(2, 0, 1)[None])
        score_fp32 = ssim_pooled_fp32(pred_t, gt_t)
        self.assertAlmostEqual(score_fp32, score, delta=1e-4)

        err = gt - pred
        total_mse = float(np.mean(err**2))
        lb_full = low_band_mse(err, radius=1.0, include_dc=True)
        self.assertAlmostEqual(lb_full, total_mse, places=10)
        self.assertGreaterEqual(low_band_mse(err, radius=0.05, include_dc=True), low_band_mse(err, radius=0.05, include_dc=False))
        self.assertGreaterEqual(lf8_mse(err), 0.0)
        lags = autocorr_lags(err, lags=(8, 16))
        self.assertEqual(set(lags.keys()), {"autocorr_h_lag8", "autocorr_h_lag16", "autocorr_v_lag8", "autocorr_v_lag16"})
        self.assertEqual(sots_pool_grid(460, 620), (232, 312))
        self.assertAlmostEqual(agg_psnr([total_mse, total_mse]), psnr(total_mse), places=10)

    def test_bootstrap_ci_and_paired_comparison(self) -> None:
        deltas = [0.4, 0.6, 0.5, 0.7]
        scenes = ["s1", "s1", "s2", "s2"]
        point, lo, hi = scene_bootstrap_ci(deltas, scenes, draws=200, seed=42)
        self.assertAlmostEqual(point, 0.55)
        self.assertGreater(lo, 0.39)
        self.assertLess(hi, 0.71)
        pc = paired_comparison([42.5, 42.7, 42.1, 42.8], [42.1, 42.1, 42.2, 42.1], scenes, draws=200, seed=42)
        self.assertEqual((pc["wins"], pc["losses"], pc["ties"]), (3, 1, 0))

    def test_eval_bn_and_conditional_checkpointing(self) -> None:
        torch.manual_seed(2)
        student = nn.Sequential(OurBlock(), OurBlock())
        with torch.no_grad():
            student(torch.randn(4, 8, 32, 32))
        ema = nn.Sequential(OurBlock(), OurBlock()).eval()
        ema.load_state_dict(student.state_dict())

        student.train()
        set_eval_bn(student)
        enable_gradient_checkpointing(student, module_types=("OurBlock",))
        ref = snapshot_bn_buffers(student)

        opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
        for flag, size in ((False, 32), (True, 64)):
            set_gradient_checkpointing_enabled(student, flag)
            opt.zero_grad(set_to_none=True)
            x = torch.randn(1, 8, size, size)
            y = torch.randn(1, 8, size, size)
            loss = (student(x) - y).pow(2).mean()
            loss.backward()
            opt.step()
            ema_update(ema, student, decay=0.995)

        verify_bn_buffers(student, ref)
        verify_bn_buffers(ema, ref)

    def test_continuation_dataset_mix50_and_random_crop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            rng = np.random.default_rng(7)
            arr = rng.integers(0, 255, (900, 900, 3), dtype=np.uint8)
            hp, gp = p / "h.png", p / "g.png"
            Image.fromarray(arr).save(hp)
            Image.fromarray(arr).save(gp)
            pairs = [ImagePair("1", "s1", hp, gp)]

            ds_patch = ContinuationDataset(pairs, mode="patch256", steps=1, effective_batch=8, seed=42)
            ds_mix = ContinuationDataset(pairs, mode="mix50", steps=1, effective_batch=8, full_hw=(456, 616), seed=42)
            self.assertEqual(len(ds_patch), 8)
            self.assertEqual(tuple(ds_patch[0][0].shape), (3, 256, 256))
            self.assertEqual(tuple(ds_mix[0][0].shape), (3, 256, 256))
            self.assertEqual(tuple(ds_mix[4][0].shape), (3, 456, 616))

            batches = build_mix50_batches([ds_mix[i] for i in range(8)])
            self.assertEqual([tuple(b[0].shape) for b in batches], [(2, 3, 256, 256), (2, 3, 256, 256), *([(1, 3, 456, 616)] * 4)])
            net = nn.Conv2d(3, 3, 3, padding=1)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
            opt.zero_grad(set_to_none=True)
            for bx, by in batches:
                loss, _, _ = raw_fft_loss(net(bx), by)
                (loss * (bx.size(0) / 8.0)).backward()
            opt.step()

            ds_rand = ContinuationDataset(pairs, mode="fullview", steps=1, effective_batch=8, full_hw=(800, 800), seed=42, random_full_crop=True)
            crops = [ds_rand[i][0] for i in range(4)]
            self.assertEqual(tuple(crops[0].shape), (3, 800, 800))
            self.assertFalse(all(torch.equal(crops[0], c) for c in crops[1:]))

    def test_script_lr_schedule_and_early_stop_semantics(self) -> None:
        from scripts.train_sots_indoor import lr_schedule

        self.assertAlmostEqual(lr_schedule(100, 1000), 1e-5, places=12)
        self.assertAlmostEqual(lr_schedule(1000, 1000), 1e-6, places=12)
        # Early stopping at step 200 on a 1,000-step cosine schedule differs from compressing total_steps to 200.
        self.assertGreater(lr_schedule(200, 1000), lr_schedule(200, 200))

    def test_lpips_scorer_dependency_and_lower_is_better_counts(self) -> None:
        from unittest import mock

        from fullview_dehaze.perceptual import LPIPSScorer

        with mock.patch.dict(sys.modules, {"lpips": None}):
            with self.assertRaises(ImportError):
                LPIPSScorer()

        lhs, rhs = [0.10, 0.12, 0.30, 0.20], [0.11, 0.15, 0.25, 0.20]
        pc = paired_comparison(lhs, rhs, ["a", "a", "b", "b"], draws=100, seed=1)
        self.assertEqual((pc["wins"], pc["losses"], pc["ties"]), (1, 2, 1))
        self.assertAlmostEqual(pc["mean_delta"], 0.0025, places=9)

    @unittest.skipUnless(importlib.util.find_spec("lpips") is not None, "optional lpips package not installed")
    def test_lpips_scorer_identity_and_shape_check(self) -> None:
        from fullview_dehaze.perceptual import LPIPSScorer

        scorer = LPIPSScorer("cpu")
        x = torch.rand(1, 3, 64, 64)
        self.assertAlmostEqual(scorer(x, x), 0.0, places=6)
        self.assertGreater(scorer(x.flip(-1), x), 0.0)
        with self.assertRaises(ValueError):
            scorer(x, x[..., :32])


if __name__ == "__main__":
    unittest.main()
