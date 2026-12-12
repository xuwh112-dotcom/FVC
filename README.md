# Full-View Continuation for Display-Scale Single-Image Dehazing

Official implementation for **"Low-Frequency Drift in Display-Scale Dehazing: Full-View Continuation Without Added Parameters"** (*Displays*), by Chunhua Cai, Jimei Gao, Qian Bai, Pengming Hu, and Wenhao Xu.

Single-image dehazing networks trained on $256\times256$ crops exhibit smooth, nearly achromatic low-frequency residual drift when evaluated on full display frames. Continuing optimization of pretrained weights near display resolution with micro-batch gradient accumulation, frozen BatchNorm statistics (`Eval-BN`), and optional size-calibrated orthonormal Fourier supervision (`NormFFT`) reduces this drift with **zero added parameters** and unchanged inference latency.

---

## Overview

- **Residual Diagnosis (`scripts/diagnose_residuals.py`)**: Decomposes frozen full-view residuals into radial Fourier bands, horizontal/vertical spatial autocorrelations, cross-channel correlations, and 6-DoF global affine ceilings.
- **Shortcut Probes (`scripts/probe_shortcuts.py`)**: Evaluates Test-Time Local Converter (TLC), local-window FFT, sliding-window tiling, and central-ROI prediction shifts.
- **Zero-Parameter Continuation (`scripts/train_sots_indoor.py`, `scripts/train_sots_outdoor.py`, `scripts/train_ntire.py`)**: Pairs equal-update `Patch-256`, `Mix-50%`, and `Full-View` continuation from identical pretrained checkpoints with `Eval-BN`, non-reentrant gradient checkpointing, EMA ($\alpha=0.995$), and `NormFFT`.
- **Paired Perceptual Check (`scripts/evaluate_lpips.py`)**: Scores LPIPS-AlexNet ($\downarrow$, FP32) of adapted, frozen, and optional `Patch-256` checkpoints on the same aligned regions used for PSNR/SSIM, with scene-clustered paired bootstrap CIs.

### Summary of Main Results

| Benchmark | Backbone | Frozen PSNR | `Patch-256` PSNR | `Full-View` PSNR | $\Delta$ vs. `Patch-256` | Added Params |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| SOTS-Indoor ($N=500$) | SFHformer (3-seed) | 43.0254 | 42.9879 | **43.6133** | +0.6254 dB | +0 |
| SOTS-Indoor ($N=500$) | PoolNet-B | 42.0152 | 42.0015 | **42.4469** | +0.4454 dB | +0 |
| SOTS-Outdoor ($N=500$) | SFHformer-OTS | 38.8292 | 38.8402 | **39.1598** | +0.3196 dB | +0 |
| DENSE-HAZE ($N=5$) | SFHformer ($800^2$) | 8.9916 | 13.1514 | **14.8498** | +1.6984 dB | +0 |
| DENSE-HAZE ($N=5$) | PoolNet-B (native) | **17.6611** | 17.2055 | 17.5509$^\ast$ | +0.3455 dB | +0 |
| NH-HAZE ($N=5$) | SFHformer ($800^2$) | 12.1953 | 16.4446 | **17.9675** | +1.5229 dB | +0 |
| O-HAZE Center-2048 ($N=5$) | SFHformer ($800^2$) | 17.2484 | 21.6584 | **22.4192** | +0.7608 dB | +0 |
| O-HAZE Tiled-800 ($N=5$) | SFHformer ($800^2$) | 18.0457 | **23.3911** | 22.9055 | −0.4856 dB | +0 |

$^\ast$Best equal-update ($300$-step) adapted arm on DENSE-HAZE; the Dense-Haze-pretrained frozen checkpoint remains higher in PSNR.

---

## Repository Structure

```text
.
├── fullview_dehaze/
│   ├── data.py          # Manifest loading, resolution alignment, deterministic crop/full-view streams
│   ├── losses.py        # L_raw, NormFFT, and multi-scale PoolNet-B objectives
│   ├── metrics.py       # PSNR, FP64 11x11 Gaussian SSIM, radial LF MSE, LF8, lag autocorr, bootstrap CI
│   ├── models.py        # SFHformer/PoolNet-B loaders, Eval-BN checks, checkpointing, EMA
│   └── perceptual.py    # LPIPS-AlexNet scorer (optional `lpips` dependency)
├── scripts/
│   ├── benchmark_latency.py
│   ├── build_manifests.py
│   ├── diagnose_residuals.py
│   ├── evaluate_lpips.py
│   ├── evaluate_paired.py
│   ├── probe_shortcuts.py
│   ├── train_sots_indoor.py
│   ├── train_sots_outdoor.py
│   └── train_ntire.py
├── manifests/
│   └── example.tsv
├── tests/
│   └── test_core.py
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Environment

```bash
pip install -r requirements.txt
```

Tested with Python 3.10+, PyTorch 2.2+ (FP32, TF32/AMP disabled for evaluation parity).

### 2. Backbones and Pretrained Weights

Clone the official backbone repositories and download their pretrained checkpoints:
- **SFHformer** (ECCV 2024): `sfhformer_haze.py` and ITS / OTS checkpoints.
- **PoolNet** (IEEE TIP 2025): `Image_dehazing/models/` (`PoolNet.py`, `layers.py`) and ITS / Dense-Haze checkpoints.

### 3. Dataset Manifests

Each training or evaluation script reads a tab-separated manifest (`img_id`, `scene`, `hazy_path`, `gt_path`; see `manifests/example.tsv`). Use `scripts/build_manifests.py` to create scene-disjoint manifests and remove overlapping scenes between RESIDE OTS and SOTS-Outdoor:

```bash
python scripts/build_manifests.py \
  --task reside-ots \
  --hazy-dir /path/to/OTS/hazy --gt-dir /path/to/OTS/clear \
  --exclude-gt-dir /path/to/SOTS/outdoor/gt \
  --out-train manifests/ots_clean_train.tsv --out-val manifests/ots_val.tsv --val-scenes 10
```

---

## Usage

### Residual Diagnosis & Shortcut Probes

```bash
# Spectral, spatial autocorrelation, and 6-DoF affine diagnosis
python scripts/diagnose_residuals.py \
  --backbone poolnet \
  --model-path /path/to/PoolNet/Image_dehazing/models \
  --ckpt /path/to/its-base.pkl \
  --manifest manifests/its_val200.tsv \
  --out-dir outputs/diag_poolnet

# TLC, local-window FFT, tiling, and central-ROI shift probes
python scripts/probe_shortcuts.py \
  --backbone sfhformer --variant its \
  --model-path /path/to/SFHformer/dehazing/models/sfhformer_haze.py \
  --ckpt /path/to/sfhformer_its.pth \
  --manifest manifests/its_val200.tsv \
  --out-dir outputs/probes_sfh
```

### SOTS-Indoor Continuation

```bash
# SFHformer Full-View (1,000 updates, L_raw, Eval-BN; multi-seed: --seed 42 / 123 / 2026)
python scripts/train_sots_indoor.py \
  --backbone sfhformer --mode fullview --steps 1000 --seed 42 \
  --model-path /path/to/sfhformer_haze.py --ckpt /path/to/sfhformer_its.pth \
  --train-manifest manifests/its_train.tsv --test-manifest manifests/sots_indoor.tsv \
  --out-dir outputs/sots_indoor_sfh_fullview

# Mix-50%, size-calibrated NormFFT (--norm-fft), 2k schedule (--steps 2000), or 200-step Train-BN control
python scripts/train_sots_indoor.py \
  --backbone sfhformer --mode mix50 --steps 1000 --seed 42 \
  --model-path /path/to/sfhformer_haze.py --ckpt /path/to/sfhformer_its.pth \
  --train-manifest manifests/its_train.tsv --test-manifest manifests/sots_indoor.tsv \
  --out-dir outputs/sots_indoor_sfh_mix50

python scripts/train_sots_indoor.py \
  --backbone sfhformer --mode fullview --steps 1000 --stop-step 200 --train-bn \
  --val-manifest manifests/its_val200.tsv --seed 42 \
  --model-path /path/to/sfhformer_haze.py --ckpt /path/to/sfhformer_its.pth \
  --train-manifest manifests/its_train.tsv --test-manifest manifests/sots_indoor.tsv \
  --out-dir outputs/sots_indoor_sfh_trainbn

# PoolNet-B Full-View
python scripts/train_sots_indoor.py \
  --backbone poolnet --mode fullview --steps 1000 --seed 42 \
  --model-path /path/to/PoolNet/Image_dehazing/models --ckpt /path/to/its-base.pkl \
  --train-manifest manifests/its_train.tsv --test-manifest manifests/sots_indoor.tsv \
  --out-dir outputs/sots_indoor_poolnet_fullview
```

### SOTS-Outdoor & NTIRE Real-Haze Benchmarks

```bash
# De-leaked OTS -> SOTS-Outdoor
python scripts/train_sots_outdoor.py \
  --mode fullview --steps 1000 --seed 42 \
  --model-path /path/to/sfhformer_haze.py --ckpt /path/to/sfhformer_ots.pth \
  --train-manifest manifests/ots_clean_train.tsv --test-manifest manifests/sots_outdoor.tsv \
  --out-dir outputs/sots_outdoor_sfh

# NTIRE SFHformer (e.g., O-HAZE Center-2048 or Tiled-800 evaluation)
python scripts/train_ntire.py \
  --backbone sfhformer --mode large800 --profile center2048 --steps 600 --seed 42 \
  --model-path /path/to/sfhformer_haze.py --ckpt /path/to/sfhformer_ots.pth \
  --train-manifest manifests/ohaze_train.tsv --test-manifest manifests/ohaze_test.tsv \
  --out-dir outputs/ntire_ohaze

# NTIRE PoolNet-B on DENSE-HAZE (300 updates from official Dense-Haze checkpoint)
python scripts/train_ntire.py \
  --backbone poolnet --mode native1600 --profile native --steps 300 --seed 42 \
  --model-path /path/to/PoolNet/Image_dehazing/models --ckpt /path/to/densehaze-base.pkl \
  --train-manifest manifests/densehaze_train.tsv --test-manifest manifests/densehaze_test.tsv \
  --out-dir outputs/ntire_dense_poolnet
```

### Paired Statistics & Latency Benchmarks

```bash
# Paired scene-clustered CI, W/L counts, and 3-seed aggregation
python scripts/evaluate_paired.py \
  --lhs-tsv outputs/sots_indoor_sfh_fullview/per_image.tsv \
  --lhs-arm fullview \
  --rhs-tsv outputs/sots_indoor_sfh_patch256/per_image.tsv \
  --rhs-arm patch256

# Batch-1 FP32 latency and peak VRAM parity
python scripts/benchmark_latency.py \
  --backbone sfhformer --variant its \
  --model-path /path/to/sfhformer_haze.py \
  --frozen-ckpt /path/to/sfhformer_its.pth \
  --adapted-ckpt outputs/sots_indoor_sfh_fullview/sfhformer_fullview_s42/ema_final.pt
```

### Paired LPIPS

```bash
pip install lpips   # optional; LPIPS-AlexNet weights are fetched by torchvision on first use
python scripts/evaluate_lpips.py \
  --backbone sfhformer --variant its \
  --model-path /path/to/sfhformer_haze.py --frozen-ckpt /path/to/sfhformer_its.pth \
  --adapted-ckpt outputs/sots_indoor_sfh_fullview/sfhformer_fullview_s42/ema_final.pt \
  --reference-ckpt outputs/sots_indoor_sfh_patch256/sfhformer_patch256_s42/ema_final.pt \
  --manifest manifests/sots_indoor.tsv
```

Negative LPIPS deltas indicate improvement; `images_improved` counts images whose LPIPS decreases.

### Unit Tests

```bash
python -m unittest tests/test_core.py
```

---

## Citation & License

```bibtex
@article{cai2026fullview,
  author  = {Cai, Chunhua and Gao, Jimei and Bai, Qian and Hu, Pengming and Xu, Wenhao},
  title   = {Low-Frequency Drift in Display-Scale Dehazing: Full-View Continuation Without Added Parameters},
  journal = {Displays},
  year    = {2026}
}
```

Supported by the Key Scientific Research Project of Colleges and Universities in Henan Province (Grant No. 27AQ520012). Released under the [MIT License](LICENSE).
