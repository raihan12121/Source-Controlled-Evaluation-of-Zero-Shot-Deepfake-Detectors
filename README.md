# Source-Controlled Evaluation of Zero-Shot Deepfake Detectors

> **Investigating what strong foundation-model baselines do and do not gain from nuisance erasure and reconstruction negatives under source-shortcut controls.**

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5%2Bcu121-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status: Research Release](https://img.shields.io/badge/Status-Reproducible_Release-success.svg)](paper/draft.pdf)

---

## 📌 Overview

Zero-shot cross-dataset deepfake detection is typically benchmarked using single aggregate AUROC scores across target datasets. However, two fundamental questions challenge the validity of these benchmarks:

1. **Do benchmark scores reflect forgery detection or dataset artifacts?** Differences in resolution, codec, crop style, and camera sensors often correlate with real vs. fake labels.
2. **Do proposed components provide real causal gains?** Method papers frequently introduce complex modules (adapters, alignment objectives, concept erasers) without ablation controls that test whether the gains survive when the module is replaced with a meaningless control.

This repository provides the complete implementation, evaluation suite, and audit protocol for:
**"Source-Controlled Evaluation of Zero-Shot Deepfake Detectors: What a Strong CLIP Baseline Does and Does Not Gain from Nuisance Erasure and Reconstruction Negatives"** (originally developed under project codename _SANE-CLIP_).

---

## 🔬 Key Scientific Findings

- **Source-Only Shortcut Audit:** A gradient-boosted classifier using only file metadata and low-level pixel statistics (never looking at facial forgery features) separates real from fake on **11 of 12 DF40 subsets** and on **WildDeepfake** (pixel statistics AUROC $0.82$–$0.995$). In contrast, Celeb-DF ($0.45$), DFDCP ($0.44$), DFD ($0.53$), and DF40-DeepFaceLab ($0.57$) are source-clean.
- **Controlled Evaluation of Nuisance Erasure (LEACE):** We implemented closed-form linear concept erasure (ridge-shrunk, class-conditional LEACE) to erase identity (ArcFace PCA), JPEG compression, and image resizing. **Controls (random concept erasure and shuffled identity erasure) reproduce the same gains**, proving that linear erasure is not the causal driver of cross-dataset generalization.
- **Reconstruction Negatives (SD-VAE):** Introducing Stable-Diffusion-1.5 VAE reconstruction negatives in training provides consistent, large gains on latent-diffusion and reconstruction benchmarks (CollabDiff $+20.0$, StyleCLIP $+8.9$, WhichFaceIsReal $+18.1$, Aligned-512 $+9.3$ AUROC), but has zero net effect on source-clean sets and introduces slight degradations on face-swap/reenactment sets (FaceShifter $-3.0$, SadTalker $-7.4$).
- **Baseline Reproduction:** Reproduces the state-of-the-art GenD LayerNorm-only CLIP ViT-L/14 baseline ($0.946$ AUROC on Celeb-DF v2, $0.888$ on DFDC).

---

## 📊 Summary Results: Detector Re-Evaluation

Detectors evaluated on our standardized crops across 17 benchmark sets, partitioned at the source-only control threshold of $0.70$ AUROC:

| Detector                                  | Clean Sets Mean AUROC (Rank) | Leaky Sets Mean AUROC (Rank) | Overall Clean Profile                    |
| :---------------------------------------- | :--------------------------: | :--------------------------: | :--------------------------------------- |
| **CLIP ViT-L/14 Baseline (GenD recipe)**  |         **.924 (1)**         |           .782 (3)           | Strongest on clean benchmarks            |
| **+ Reconstruction Negatives (ViT-L/14)** |           .917 (3)           |         **.822 (1)**         | Dominates diffusion/reconstructions      |
| **Forensics Adapter** (CVPR 2025)         |           .918 (2)           |           .709 (6)           | Strong on face-swaps; drops on synthetic |
| **Effort** (ICML 2025)                    |           .898 (4)           |           .816 (2)           | Balanced generalizer across sets         |
| **CLIP ViT-B/16 Baseline**                |           .862 (5)           |           .726 (5)           | Lightweight development backbone         |
| **SBI** (CVPR 2022)                       |           .826 (6)           |           .638 (9)           | Self-blended training baseline           |
| **Xception** (DeepfakeBench)              |           .763 (7)           |           .681 (7)           | Classical supervised CNN                 |
| **UnivFD (Linear Probe)** (CVPR 2023)     |           .752 (8)           |           .781 (4)           | Frozen-feature linear head               |
| **UnivFD (kNN Probe)**                    |           .648 (9)           |           .643 (8)           | Nearest-neighbor retrieval               |

_Detailed per-dataset tables and ablation ladders are available in [`outputs/tables/T8_baselines.md`](outputs/tables/T8_baselines.md) and [`outputs/tables/T_audit.md`](outputs/tables/T_audit.md)._

---

## 🏗️ Method Architecture

```
                       Input Face Crop (224x224, Aligned)
                                       │
                                       ▼
                     Pretrained Vision Encoder (CLIP ViT-L/14)
                   [Only LayerNorm parameters trainable: ~0.03%]
                                       │
                                       ▼
                       CLS Token Representation (z)
                                       │
                                       ▼
                           L2-Norm Hypersphere Projection
                                       │
              ┌────────────────────────┴────────────────────────┐
              │                                                 │
    [During Training: A3-A5]                                    │
    Linear Nuisance Eraser E(z)                                 │
    Z = [ArcFace-PCA, JPEG, Res]                                │
    [LEACE Closed-Form, No Grad]                                │
              │                                                 │
              └────────────────────────┬────────────────────────┘
                                       ▼
                            Linear Projection Head
                                       │
                                       ▼
                                 Logit Output
                       Loss = BCE + 0.1*Align + 0.5*Uniform
```

### Key Training Principles:

1. **LayerNorm-Only Tuning:** Only affine LayerNorm parameters ($\approx 40\text{k}$ for B/16, $\approx 103\text{k}$ for L/14) are fine-tuned, preserving CLIP's zero-shot geometry while preventing catastrophic overfitting.
2. **Same-Source Pairing:** Batches enforce $50\%$ same-source real/fake pairs, penalizing the model from relying on background/context shortcuts.
3. **Reconstruction Negatives:** $20\%$ of training slots replace fakes with real images reconstructed via Stable Diffusion 1.5 VAE (`sd-vae-ft-mse`) without denoising.

---

## 📁 Repository Structure

```
.
├── configs/                    # Experiment configuration files
│   └── base.yaml               # SANE-CLIP base model & training configuration
├── data/
│   ├── keep_lists/             # Curated video selections for reproducibility (DFDC, DFDCP, Celeb-DF)
│   ├── lists/                  # Standardized dataset indexing files
│   └── manifests/              # Validated evaluation manifests & split definitions
├── docs/                       # Project documentation & execution blueprints
│   ├── MASTER_PIPELINE.md      # A-to-Z step execution log, hardware specs & design rationale
│   ├── Q1_Paper_Blueprint.md   # Core scientific proposal, hypotheses & validation gates
│   └── Q1_PLAN.md              # Milestones, task timelines & verification protocol
├── outputs/
│   ├── figures/                # Confusion matrices, ROC curves, and calibration plots
│   └── tables/                 # Markdown & CSV summary tables (T8 baselines, T_audit)
├── paper/                      # Publication drafts & academic briefs
│   ├── draft.md                # Full academic paper draft
│   ├── draft.pdf               # Compiled manuscript PDF
│   └── references.md           # Annotated bibliography & citation verification
├── scripts/                    # Numbered executable pipeline (Steps 00 through 47)
│   ├── 00_audit_data.py        # Verify raw datasets & check sample integrity
│   ├── 01_make_lists.py        # Generate unified video lists across all datasets
│   ├── 02_extract_faces.py     # Resumable GPU face extraction & 5-point alignment (RetinaFace)
│   ├── 03_ingest_precropped.py # Ingest pre-cropped sets (DFDCP, WildDeepfake, DF40)
│   ├── 04_make_recon.py        # Generate SD-1.5 VAE training & SDXL VAE test reconstructions
│   ├── 05_identity.py          # ArcFace extraction & PCA-64 identity manifold fitting
│   ├── 06_build_manifest.py    # Compile train/val/test manifests with strict leakage checks
│   ├── 07_source_only_control.py # Gradient-boosted metadata & pixel-shortcut classifier
│   ├── 08_evaluate_all.py      # Unified cross-dataset evaluator with bootstrap CIs
│   ├── 10_univfd_baseline.py   # UnivFD CLIP probe baselines
│   ├── 11_effort_eval.py       # Effort (ICML 2025) evaluation wrapper
│   ├── 12_forada_eval.py       # Forensics Adapter (CVPR 2025) evaluation wrapper
│   ├── 13_sbi_eval.py          # Self-Blended Images (CVPR 2022) evaluation wrapper
│   ├── 14_xception_eval.py     # Xception baseline evaluation wrapper
│   ├── 16_erasure_grid.py      # Closed-form LEACE grid and dimension sweep
│   ├── 30_run_ladder.py        # Automated ablation ladder runner
│   ├── 40_robustness_calibration.py # Perturbation sweeps (JPEG, blur, resize, noise) & ECE
│   ├── 44_confusion_matrices.py# Generate high-resolution confusion matrix figures
│   └── train.py                # Main engine entrypoint for training & fine-tuning
├── src/
│   └── saneclip/               # Core Python library
│       ├── data/               # Manifest loaders, face geometry, and paired samplers
│       ├── engine.py           # Training loop, evaluation, and optimizer scheduling
│       ├── erasure.py          # Closed-form LEACE linear concept eraser implementation
│       ├── external_eval.py    # Standardized evaluation harness for external baselines
│       ├── losses.py           # Alignment, uniformity, and classification objectives
│       ├── metrics.py          # AUROC, EER, and bootstrap confidence intervals
│       ├── models.py           # Pluggable backbones (OpenAI CLIP, LAION, DINOv2)
│       └── probes.py           # Linear and ridge probes for nuisance leakage estimation
└── tests/                      # Pytest test suite for data loaders, models, and erasure
```

---

## 🚀 Getting Started

### 1. Prerequisites & Environment Setup

Python **3.11** with CUDA-enabled PyTorch is recommended:

```bash
# Clone the repository
git clone https://github.com/raihan12121/SANE-CLIP.git
cd SANE-CLIP

# Install core dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install open-clip-torch transformers timm scikit-learn pandas numpy pyyaml tqdm
pip install insightface onnxruntime-gpu diffusers imagehash pytest
```

### 2. Verify Installation

Run the test suite to ensure all geometry, metric, and erasure modules function correctly:

```bash
pytest tests -q
```

---

## 🏃 Reproduction Workflow

### Step 1: Preprocessing & Manifest Construction

To build the manifests from raw datasets:

```bash
# 1. Audit datasets
python scripts/00_audit_data.py

# 2. Build index lists
python scripts/01_make_lists.py

# 3. Extract aligned 224x224 faces (RetinaFace with 1.3x margin)
python scripts/02_extract_faces.py --dataset ffpp

# 4. Generate SD-VAE reconstruction pairs
python scripts/04_make_recon.py

# 5. Extract ArcFace features & fit train-only PCA-64
python scripts/05_identity.py

# 6. Build and validate leak-free manifests
python scripts/06_build_manifest.py
```

### Step 2: Training the Detector

Train the baseline model using the verified GenD recipe (CLIP ViT-L/14 or ViT-B/16):

```bash
# Train ViT-B/16 (fast development baseline)
python scripts/train.py --config configs/base.yaml --set model.name=ViT-B-16 train.seed=0 --out outputs/B16_A1_seed0

# Train ViT-L/14 (primary model)
python scripts/train.py --config configs/base.yaml --set model.name=ViT-L-14 train.seed=0 --out outputs/L14_A1_seed0

# Train with Reconstruction Negatives (A2)
python scripts/train.py --config configs/base.yaml --set model.name=ViT-L-14 data.recon_frac=0.2 train.seed=0 --out outputs/L14_A2_seed0
```

### Step 3: Run the Source-Only Control Audit

Audit any evaluation set to detect whether metadata or low-level pixel cues predict the label:

```bash
python scripts/07_source_only_control.py --manifest data/manifests/eval_celebdf.csv
```

### Step 4: Evaluate Across Benchmarks

Evaluate checkpoints across zero-shot datasets:

```bash
python scripts/08_evaluate_all.py --ckpt outputs/L14_A1_seed0/best_model.pt --sets celebdf dfdc dfd dfdcp wild aligned_224 aligned_512
```

---

## 🛡️ Leakage Auditing & Quality Controls

To prevent data contamination and spurious shortcuts:

1. **Perceptual Hash Auditing:** Every batch of train crops is verified against evaluation sets via perceptual hashing (`imagehash.phash`) with minimum Hamming distance constraints.
2. **Video-Level Split Isolation:** Video IDs and actor identities never bridge training, validation, or test partitions.
3. **No Quality-Biased Filtering:** Frames are sampled uniformly without Laplacian sharpness filtering (which was proven to disproportionately drop low-quality real frames, introducing artificial class bias).
4. **Validation-Locked Thresholds:** Operating decision thresholds are strictly locked at $5\%$ FPR on the source (FaceForensics++) validation set and evaluated zero-shot without target-domain recalibration.

---

## 📜 Citation

If you use this codebase, audit protocol, or benchmark splits in your research, please cite:

```bibtex
@article{saneclip2026sourcecontrol,
  title   = {Source-Controlled Evaluation of Zero-Shot Deepfake Detectors: What a Strong CLIP Baseline Does and Does Not Gain from Nuisance Erasure and Reconstruction Negatives},
  author  = {Raihan Molla, Muhammad and Contributors},
  journal = {Preprint},
  year    = {2026}
}
```

---

## 📄 License

This codebase is licensed under the [MIT License](LICENSE). Note that evaluated third-party benchmark datasets (FaceForensics++, Celeb-DF, DFDC, DF40) are subject to their respective research use agreements.
