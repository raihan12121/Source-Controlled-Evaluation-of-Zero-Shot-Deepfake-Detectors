# Phase 7 results: reproducibility

Date: 2026-12-04. This document follows the Phase 7 plan in `paper/AUDIT_draft_v4.md`, Section D ("Reproducibility").
- **What it does:** for every item the paper must state, it records the value **as found in the code, configs and files of this repository**, with the file it comes from.
- **The manuscript has not been edited.** Phase 8 writes these values into the methods and supplement. Nothing is committed and nothing was published or uploaded.
- **New files:**
  - `outputs/tables/phase7_sha256.txt`: external, backbone and autoencoder weights;
  - `outputs/tables/phase7_sha256_own.txt`: our 21 trained checkpoints.
- **Where a value could not be established from the repository, it says so.** It is not filled in from memory.

## 1. Summary

| item | status |
|---|---|
| Dataset versions, splits, inclusion rules | in `phase2/provenance_table.csv`; licence and codec-history columns still marked "needs documentation" (Phase 2) |
| Frame sampling | established per set (§3.1); **the rule differs between sets** and the paper must say so |
| Face detector, alignment, margin, crop size | established (§3.2); **precropped sets are not re-detected** |
| Resize kernel and normalisation per detector | established for all 24 detectors (§3.3) |
| Checkpoint source and SHA-256 | SHA-256 for all 16 external checkpoints, the CLIP ViT-L/14 weights and both E6 autoencoders. **Not available locally:** CLIP ViT-B/16 (open_clip `openai`) and the SDXL VAE are no longer in the cache. Download URLs of the external checkpoints were not recorded (§3.4). |
| Training hyperparameters and seeds | established from `config_resolved.yaml` of every run (§3.5) |
| Software versions and GPU | recorded for the **current** environment (§3.6). The versions at the time of each run were not logged, so they cannot be confirmed. |
| Probe hyperparameters and features | established (§3.7). **Finding:** the "border" features do not exclude the face (§2). |
| Matching settings | established (§3.8) |
| Bootstrap B, seed, unit | established (§3.9) |
| Release artifacts | present locally (§4). Licences restrict what can be released. |

## 2. Finding: the probe sees the face

`scripts/47_leak_probes.py` (`feats`) computes 46 features per crop:
- **colour** (6): channel means and SDs, whole crop.
- **sharpness** (4): Laplacian variance and three per-channel high-pass means, whole crop.
- **frequency** (25): radial power spectrum and a high-frequency ratio, whole crop.
- **compression** (3): 8×8 blockiness horizontally and vertically, plus PNG file size, whole crop.
- **border** (8): computed on the **outer 20% band** of the crop.

The crop is 1.3 × the larger side of the face box (`src/saneclip/data/faces.py`, `align_crop`), so the face box ends about 11.5% of the side from the edge. The 20% band therefore **overlaps the face box by about 8.5% of the side** along its longer axis, where blending seams lie.

**Consequences:**
- **The draft's wording is wrong.** "A border-only probe that never sees the face" (abstract, §4) and "ours deliberately never sees the forgery" (§2, about Pagon et al.) are not accurate. The all-feature probe uses the whole crop, and the border subset includes the face edge.
- **Correct wording:** "a probe on hand-crafted low-level image statistics, with an outer-band subset".
- **Already corrected** in PHASE5 (A16) and PHASE6 (§2.1, §3, §4, §5).
- **E4** used a narrower band (11.5%, outside the face box) for its masked view. Its correlations are with the 20%-band probe. Both bands should be named when E4 is reported.
- **No number changes.** This is a description error, not a computation error.

## 3. Values the paper must state

### 3.1 Frame sampling and set sizes (from the manifests and extraction scripts)

| set group | source of crops | frames per video | sample |
|---|---|---|---|
| FF++ (train/val/test), FaceShifter, Celeb-DF, DFD, DFDC | raw videos → `scripts/02_extract_faces.py` | up to **32 uniformly spaced** frames (`sample_frame_indices`, `--frames 32`); median 32 | all test videos of the set (e.g. Celeb-DF 515 videos, 16,095 crops; DFDC 2,238 videos) |
| DFDCP | pre-cropped release → `scripts/03_ingest_precropped.py` | median 32 | 654 videos, 17,222 crops |
| WildDeepfake | pre-cropped release | as released, median 30 per clip (2–146) | 174 clips, 6,768 crops |
| DF40 (24 methods) | pre-cropped release | images or frames as released (e.g. FSGAN median 3 per video; synthesis sets 1) | at most 2,000 per class per method, fixed seed (`--cap 2000`; selection in `data/lists/df40_selected.csv`) |
| Celeb-DF++ (21 methods) | raw videos → `02_extract_faces.py --frames 8` | **8** | 970 videos, 7,419 crops (official test videos; 797 fake / 173 real per Phase 1) |
| DeepSpeak v2 subset | raw videos via HTTP range reads → `scripts/51_deepspeak_extract.py --frames 8` | **8** (5–8) | 1,200 videos, 9,576 crops |

**The draft's "8 frames per video" (Celeb-DF++) is correct for that set only.** The paper must state the per-set rule.

### 3.2 Face detection and cropping

- **Detector:** insightface `buffalo_l`, detection module only (RetinaFace), `det_size` 640, on GPU (`scripts/02_extract_faces.py`).
- **Face choice:** the largest face. Faces with shorter side < 80 px are rejected (`--min_face 80`). No Laplacian filter (`--min_lapvar 0`).
- **Alignment and crop:** roll alignment by the eye line (no rotation if |angle| > 45°), square crop of side 1.3 × max(box w, h) around the box centre, cut at native resolution (bilinear affine warp, black border), resized to **224 × 224** with INTER_AREA when shrinking and INTER_CUBIC when enlarging, stored as PNG (`src/saneclip/data/faces.py`).
- **Pre-cropped sets (DFDCP, WildDeepfake, DF40):** no detection. Non-square images are centre-cropped to a square, then resized to 224 with the same kernels (`faces.to224`). Their crop geometry is the dataset's own.
- **E1 and E4 crops** use the same code (`align_crop`, min face 80, max roll 45).

### 3.3 Input preprocessing per detector (all start from the same 224 PNG crop)

| detector(s) | input to the network | normalisation | code |
|---|---|---|---|
| our CLIP models (L14/B16, A1/A2/A2F/A2vq), UnivFD (linear, kNN) | 224, no resize | OpenAI CLIP mean (0.4815, 0.4578, 0.4082), SD (0.2686, 0.2613, 0.2758) | `src/saneclip/data/dataset.py`; `scripts/10_univfd_baseline.py` |
| Effort | 224, no resize | CLIP mean/SD | `scripts/11_effort_eval.py` |
| Forensics Adapter | bilinear resize 224 → 256 | CLIP mean/SD | `scripts/12_forada_eval.py` |
| SBI | un-normalise to [0, 1], bilinear resize 224 → 380 | none (RGB in [0, 1]) | `scripts/13_sbi_eval.py` |
| Xception (DeepfakeBench checkpoint) | un-normalise, bilinear 224 → 256 | mean = SD = 0.5 | `scripts/14_xception_eval.py` |
| 12 DeepfakeBench detectors | un-normalise, bilinear 224 → 256 | the detector config's mean/SD (default 0.5) | `scripts/50_deepfakebench_eval.py` |

**Score:**
- External detectors: softmax probability of "fake".
- Video AUROC: mean of frame scores per video (`saneclip.metrics`).
- Official-preprocessing variants (Phase 3): DeepfakeBench geometry 256 and SBI geometry 380 (`scripts/82`, `89`; PHASE3 §2).

### 3.4 Checkpoints and their SHA-256 (`outputs/tables/phase7_sha256.txt`)

| model | file | SHA-256 (first 16 hex) | source as recorded in the repository |
|---|---|---|---|
| Effort (FF++) | `external/weights/effort_ffpp.pth` | 8d86711f098d16b4 | authors' release (`scripts/11` docstring); code: YZY-stack/Effort-AIGI-Detection @ 96f5dea |
| Forensics Adapter (FF++) | `external/weights/forada_ffpp.pth` | 3d87f9bfabb2a4ab | authors' release; code: OUC-VAS/ForensicsAdapter @ a4cc94f |
| SBI (FF++ c23) | `external/weights/sbi_ffc23.tar` | 2b05c2ba36ccb9e9 | authors' release; code: mapooon/SelfBlendedImages @ d6d9a35 |
| Xception (DeepfakeBench) | `external/weights/xception_best.pth` | dd61186f9ac8e99a | DeepfakeBench release; code: SCLBD/DeepfakeBench @ f188b1c |
| 12 DeepfakeBench detectors | `external/weights/deepfakebench/*_best.pth` | see file | DeepfakeBench **v1.0.1** release weights, CC BY-NC 4.0 (`docs/MASTER_PIPELINE.md`) |
| CLIP ViT-L/14 (HF format, used by Effort) | `external/weights/clip-vit-large-patch14/model.safetensors` | a2bf730a0c7debf1 | openai/clip-vit-large-patch14 |
| CLIP ViT-L/14 (OpenAI `.pt`, Forensics Adapter) | `~/.cache/clip/ViT-L-14.pt` | b8cca3fd41ae0c99 | OpenAI CLIP release; the hash equals the one in OpenAI's download URL, which the loader verifies. |
| CLIP ViT-L/14 (open_clip `openai`, our L14 models and UnivFD) | HF cache `timm/vit_large_patch14_clip_224.openai` | 9ce2e8a8ebfff379 | HF revision 18d0535469bb561bf468d76c1d73aa35156c922b, `open_clip_model.safetensors`; open_clip 3.3 prefers the HF hub over the OpenAI URL |
| SD-1.5 VAE (`stabilityai/sd-vae-ft-mse`) | `data/models/sd-vae-ft-mse/` | a1d993488569e928 | HF revision 31f26fdeee1355a5c34592e401dd41e45d25a493 (E6 check: it reproduces the stored training negatives, mean \|diff\| 0.007) |
| VQ-f4 (`CompVis/ldm-celebahq-256`, vqvae) | `data/models/ldm-celebahq-256/vqvae/` | 051f55600f2ae1a0 | HF revision 03978f22272a3c2502da709c3940e227c9714bdd |
| CLIP ViT-B/16 (open_clip `openai`, our B16 models) | HF cache `timm/vit_base_patch16_clip_224.openai` | 4b8699299b1e8997 | HF revision 977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d, `open_clip_model.safetensors`; **matches the SHA-256 published by Hugging Face**. (The earlier "not available" was wrong: the file was cached under the hub name.) |
| SDXL VAE (`stabilityai/sdxl-vae`, aligned_224 test set) | not cached | 1598f3d24932bcfe (published) | HF revision 6f5909a7e596173e25d4e97b07fd19cdf9611c76, unchanged since 2023-08-04, so it is the revision we used. The hash is the published one of `diffusion_pytorch_model.safetensors`, the file diffusers loads by default; it was not checked against a local copy. |

- **Download sources** (from each project's README at the recorded commit; added 2026-12-04):
  - Effort, FF++ checkpoint: Google Drive file id `1m4fyJecABU-Yk3bJ4b1WhUwQa0xCkMLI` (Effort-AIGI-Detection README, "Download checkpoints").
  - Forensics Adapter: Google Drive file id `1UlaAUTtsX87ofIibf38TtfAKIsnA7WVm` (ForensicsAdapter README, "Model Weights").
  - SBI, FF-c23: Google Drive file id `1X0-NYT8KPursLZZdxduRQju6E52hauV0` (SelfBlendedImages README, "Pretrained model").
  - Xception and the 12 DeepfakeBench detectors: GitHub release `SCLBD/DeepfakeBench` v1.0.1 (published 2023-11-25).
- **Published hashes:** none of these projects publishes a checksum (the GitHub API returns no digest for the v1.0.1 assets; Google Drive gives none). The **byte sizes of all 13 DeepfakeBench files match the v1.0.1 release assets exactly**. For the three Google Drive files, our SHA-256 values are the only record.
- **Our 21 trained checkpoints** (L14 A1/A2 × 3 seeds, B16 90-epoch, B16 pilot A1/A2/A2F × 3, E6 A2vq × 3, plus `L14_paired_seed0` and `L14_unpaired_seed0`) are hashed in `phase7_sha256_own.txt`. They are LayerNorm-only and about 0.2–0.4 MB each.

### 3.5 Training (from each run's `config_resolved.yaml`)

**Shared by all runs:**

| setting | value |
|---|---|
| Training data | FF++ c23 official split: 129,028 train and 21,057 val crops from 4,757 videos, 32 frames per video (`data/manifests/train_val.csv`) |
| Pretrained weights | OpenAI CLIP (`pretrained: openai`) |
| Trained parameters | LayerNorm affine parameters and the linear head only |
| Features and head | L2-normalised features, fixed logit scale 10 |
| Loss | cross-entropy + alignment (α = 0.1) + uniformity (β = 0.5) |
| Batches | half of each batch same-source real/fake pairs (`paired_frac` 0.5); micro-batch 64 × accumulation 2 = 128 |
| Schedule | 200 steps per epoch; lr 3e-4 → 1e-5, 1 warm-up epoch |
| Augmentation | JPEG p 0.5, quality 40–100; resize p 0.3, factor 0.4–1.0; blur p 0.1 |
| Checkpoint selection | per-epoch validation on a fixed 200-video FF++ val subset; final threshold on all val |
| Eraser | off in all reported A1/A2/A2F/A2vq runs (`erasure.enabled: false`) |

**Per run:**

| run | backbone | epochs | reconstruction negatives (`recon_frac`) | seeds | val every |
|---|---|---|---|---|---|
| L14 A1 | ViT-L/14 | 90 | 0 | 0, 1, 2 | 5 |
| L14 A2 | ViT-L/14 | 90 | 0.2, SD-1.5 VAE | 0, 1, 2 | 5 |
| B16 A1 (90 ep) | ViT-B/16 | 90 | 0 | 0 | 5 |
| B16 A1 / A2 / A2F (pilot) | ViT-B/16 | 12 | 0 / 0.2 / 0.2 + high-frequency swap (cutoff 0.25) | 0, 1, 2 | 1 |
| E6 A2vq | ViT-B/16 | 12 | 0.2, VQ-f4 (`train_val_vq.csv`) | 0, 1, 2 | 1 |

- `max_minutes` 95 (a per-run time guard), `workers` 2 or 4: neither affects the model.
- The erasure experiments (§6.1 of the draft, `outputs/E3_pilot` A3 etc. and `E5_controls`) were not re-audited. Their configs are in the same files.

### 3.6 Software and hardware

**Recorded on 2026-12-04, current environment:**

| component | version |
|---|---|
| Python, OS | Python 3.11.0, Windows 11 (10.0.26300) |
| PyTorch stack | PyTorch 2.5.1+cu121, CUDA 12.1, cuDNN 9.1.0, torchvision 0.20.1 |
| Model libraries | open_clip 3.3.0, timm 1.0.24, transformers 4.57.1, diffusers 0.32.2, efficientnet_pytorch 0.7.1 |
| Scientific Python | scikit-learn 1.8.0, NumPy 2.2.6, pandas 3.0.0, SciPy 1.16.2 |
| Image and face | OpenCV 4.13.0, Pillow 11.1.0, insightface 2.1 (onnxruntime 1.23.2), imagehash 4.3.2 |
| Video | FFmpeg 9.0.1 (E1 re-encoding) |
| GPU | NVIDIA GeForce RTX 4060, 8 GB, driver 616.56 |

**Caveat:** no run logged its library versions. Results from October 2026 may have been produced with earlier versions. The re-check (`RECHECK_PHASE1_4.md`) reproduces the aggregated numbers from stored predictions with the current versions. Detector scores were not regenerated.

### 3.7 Separability probe

**Features:** the 46 features of §2, from `scripts/47_leak_probes.py`.

**v2 probe** (`scripts/72_leak_probes_v2.py`, the one the paper should use, PHASE5 §1.2):

| setting | value |
|---|---|
| Sample | at most 2,000 crops per class (DeepSpeak 3,000), seed 0 |
| Classifier | HistGradientBoostingClassifier, `max_iter` 150, `random_state` 0 |
| Cross-validation | StratifiedGroupKFold(5, shuffle, seed = repeat), grouped by `cv_group` (Celeb-DF identity where readable, else source video; `src/saneclip/provenance.py`); 5 repeats |
| Interval | group bootstrap, B = 500, on the repeat-averaged scores |
| Permutation null | 50 permutations over evaluation units |
| Feature subsets | per group, plus all features with and without file size |

**Table 1 (v1) probe:** `scripts/47`, GroupKFold(5) by video, same classifier.

### 3.8 Matching (`scripts/61_leak_matched_eval.py`)

| setting | value |
|---|---|
| Propensity model | out-of-fold HGB (as §3.7) on the 38 colour, sharpness, frequency and compression features; the 8 border features are held out |
| Matching | 1:1 greedy nearest neighbour on the logit, without replacement, random order of fakes (seed 0), search window ±40 neighbours, caliper 0.2 × SD of the logit |
| Usability | a set needs ≥ 150 pairs |
| Folds | by video in `scripts/61`, by `cv_group` in the source-held-out rerun (`scripts/98`, E2) |

### 3.9 Bootstraps

| analysis | script | B | seed | resampling unit |
|---|---|---|---|---|
| cross-set statistics, head-to-head, leak dependence | `scripts/73` | 2,000 | 0 and 1 | two-stage: 11 source clusters, then source units within sets (`boot_unit`); BCa |
| injection | `scripts/76` | 2,000 | 0 | identities (Celeb-DF, DFD) or source videos (DFDC, DFDCP) within set; four sets fixed |
| matched re-scoring | `scripts/77` | 2,000 | 0, 1; matching re-run with seeds 1–5 | as `scripts/73` |
| Celeb-DF++ | `scripts/78` | 2,000 | — | identities shared across the 21 sets, with or without generator resampling |
| E1 / E3 / E5 | `scripts/92` / `95` / `97` | 500 / 500 / 1,000–2,000 | 0 | video / video (paired) / identity, generator or set |

## 4. Release artifacts (present locally; nothing has been uploaded)

| artifact the audit asks to release | present | size | note |
|---|---|---|---|
| per-video predictions, all detectors and sets | yes: 5,449 `preds_*.csv` under `outputs/E0` and `outputs/E3_pilot`, plus 54 under `outputs/E6` | about 2 GB with checkpoints | per-crop scores. Video scores are their mean; release both or the per-crop file plus the rule. |
| manifests with source-video and identity IDs | manifests yes (`data/manifests/eval_*.csv`, `source_video_id`); identity and bootstrap units are **derived** by `src/saneclip/provenance.py` | small | release the derived `boot_unit` and `cv_group` columns as a file, so users need not run the code |
| probe feature matrices | yes: `outputs/cache_v2/feats_*.npz` | 64 MB | v2 probe features |
| our checkpoints | yes (21) | < 10 MB in total | hashes in `phase7_sha256_own.txt` |

**Licences that restrict release** (to check before publishing; not established here):
- the face crops themselves derive from FF++, Celeb-DF, DFDC, DFD, WildDeepfake, DF40, Celeb-DF++ and DeepSpeak, each under its own terms. DeepSpeak and Deepfake-Eval-2024 are gated and evaluation-only.
- the DeepfakeBench weights are CC BY-NC 4.0.

Releasing predictions and features keyed by file path is likely safer than releasing images, but each dataset's terms must be read first.

## 5. Open items after Phase 7

1. **Done 2026-12-04:** download sources recorded (§3.4); no project publishes a hash; DeepfakeBench sizes match the release.
2. **Done 2026-12-04:** ViT-B/16 hashed from the HF cache (matches the published hash); SDXL VAE revision and published hash recorded (not verified locally).
3. Fill the licence and codec-history columns of the provenance table (Phase 2), and check each dataset's terms before any release.
4. From now on, log library versions with each run (for example, `pip freeze` next to `config_resolved.yaml`).
5. Write the outer-band correction (§2) into the paper in Phase 8.
