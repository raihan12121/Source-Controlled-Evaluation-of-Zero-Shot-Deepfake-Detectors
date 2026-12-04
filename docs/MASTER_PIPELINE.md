# SANE-CLIP Master Pipeline (A to Z)

Source-Aligned, Nuisance-Erased CLIP for generalizable deepfake detection.
Standalone: nothing here depends on any earlier project. All paths are relative to `SANE-CLIP/`.

Status legend: **[exists]** = already in the folder and tested; **[to write]** = script/module still to be written; **[to download]** = needs an extra download.
Honesty note: nothing below is a tested research result. Every number quoted from other papers must be re-verified from the paper before citing. "Targets" are hypotheses, not promises.

---

## 0. What you will achieve, what improves, what is novel

### 0.1 Deliverables
1. A reproducible deepfake-detection codebase (data pipeline, training, evaluation, probes, controls).
2. A source-matched evaluation protocol and a released aligned diffusion benchmark.
3. A full results package: main table, DF40 per-method table (original and matched), ablation ladder, mechanism probes, controls, robustness, efficiency.
4. A paper (target: Q1 applied journal, IEEE TIFS if hard-set wins hold) plus code/splits release.

### 0.2 The improvement we are testing (hypotheses with success criteria)
| # | Hypothesis | Success criterion |
|---|---|---|
| H1 | A properly tuned CLIP baseline (LayerNorm-only + L2-norm) is reproducible on our data | Our GenD-recipe run is within about 2 AUROC of the published number on Celeb-DF v2 and DFDC |
| H2 | Source-aligned data (same-source pairs + reconstruction negatives) improves zero-shot AUROC over the same recipe without them | Gain on the hard sets, paired-bootstrap significant, consistent across seeds |
| H3 | Nuisance erasure reduces nuisance decodability (identity, compression, resolution, source) | Held-out probe accuracy drops toward chance; random-concept and shuffled-identity erasure do NOT drop it |
| H4 | H3 translates into better generalization | AUROC gain on DF40 cross-generator and aligned diffusion sets beyond H2; controls are worse than true erasure |
| H5 | A lightweight temporal head over frame embeddings adds value on video sets | Gain over mean pooling on DFDC/DFDCP/Celeb-DF with 3+ seeds |

If H4 fails but H1-H3 hold, the paper is a diagnostic paper: nuisance leakage is measurable and erasable but is not the bottleneck. That is still publishable, provided the evidence is rigorous.

### 0.3 What is novel (and what is not)
Novel (to our knowledge; **re-verify with a literature search in week 1 and before submission**):
1. **Closed-form linear nuisance erasure inside a LayerNorm-tuned foundation-model deepfake detector.** Prior identity-leakage work (Implicit Identity Leakage, CVPR 2023) used an architectural remedy; adversarial GRL-style methods are unstable and unprovable. LEACE gives a provable linear guarantee.
2. **A multi-nuisance concept set** (face-recognition identity + JPEG quality + resize factor) where compression/resolution labels are *free* because our augmentation logs them. Dataset-of-origin is used only as a *probe* target at evaluation (training uses a single source dataset, so it cannot be an erasure target).
3. **Identity defined from the pixels shown** (ArcFace embedding of the actual face, so a face-swap fake carries the swapped-in identity), not from video IDs.
4. **Combining same-source pairing with reconstruction negatives** for face detection, with a clean ablation.
5. **A source-matched evaluation protocol**: source-only control classifier on every benchmark, matched-resolution variants of DF40, and an aligned reconstruction benchmark with a different decoder at test time.
6. **Mechanism evidence** (probes before/after erasure, relation to AUROC gain, controls) instead of only reporting numbers.
7. **A temporal head** over frame embeddings, addressing a limitation listed in the GenD paper (frame averaging only).

Not novel (credit and cite): LayerNorm-only tuning and L2-norm/alignment/uniformity (GenD, arXiv 2508.06248); reconstruction negatives (Aligned Datasets, arXiv 2410.11835); LEACE itself (arXiv 2306.03819); DF40 and DeepfakeBench as benchmarks.

---

## 1. The architecture

```
frame crop (224x224, aligned, lossless)
      |
 Backbone  (pluggable; only LayerNorm params trainable, ~0.03%)
      |   CLIP ViT-L/14 (main) | CLIP ViT-B/16 (development) | DINOv3 ViT-L/16 | PE-core-L (alternates)
      v
 CLS token -> L2-normalise  z (unit hypersphere)
      |
 Nuisance Eraser  E(z) = z - (z - mu) A      A, mu from closed-form LEACE, refit each epoch, no gradient
      |            nuisance Z = [ArcFace-PCA(64), JPEG quality, resize factor]  (constant columns are dropped automatically)
      v
 Frame head: Linear -> logit                 loss = BCE + 0.1 * Alignment + 0.5 * Uniformity
      |
 (video datasets)  Video head, trained AFTER the frame model on frozen embeddings:
      |             mean pooling (default)  or  attention pooling over 32 frame embeddings (SANE-T)
      v
 video score
```

### 1.1 Model zoo (what is in the pipeline and why)
| Role | Model | Why |
|---|---|---|
| Main backbone | CLIP ViT-L/14 (OpenAI weights, already cached at `~/.cache/clip/ViT-L-14.pt`) | Strongest published base for this recipe; DF40 reports CLIP outperforms other detectors |
| Dev backbone | CLIP ViT-B/16 **[to download]** | About 4x cheaper, used for ablations and 5-seed runs on an 8 GB GPU |
| Alternate backbones | DINOv3 ViT-L/16, PE-core-L **[to download; check availability, license, LayerNorm layout]** | GenD evaluated both; shows the method is not tied to one encoder |
| Optional fusion | Concatenate erased CLIP + DINOv3 embeddings | Tests complementary pretraining; extension, not required |
| Face detection/alignment | RetinaFace via insightface `buffalo_l` **[to install]** | Same detector family used by DeepfakeBench/GenD, so crops are comparable |
| Identity | ArcFace (insightface `buffalo_l` recognition) **[to install]** | Real face-recognition embedding for the nuisance concept; non-commercial research licence |
| Reconstruction | SD-1.5 VAE (train) and SDXL VAE (test) via `diffusers` **[to install and download]** | Different decoders at train vs test checks cross-decoder generalization |
| Baselines | UnivFD (CLIP linear probe/kNN), GenD/LNCLIP, Effort, Forensics Adapter, SBI, Xception; video: TALL / X-CLIP | Fair comparison, re-run on identical splits and preprocessing; DeepfakeBench lists CLIP, SBI, Effort and video detectors |
| Temporal head | Small attention-pooling module (about 0.3M params) | Adds temporal evidence cheaply, trained on frozen frame embeddings |

---

## 2. Final data inventory (what is on disk now)

| Dataset | Path under `Datasets/` | Content | Role |
|---|---|---|---|
| FF++ C23 | `FaceForensics++ dataset(C23)/FaceForensics++_C23/` | 1,000 originals; Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter (1,000 each); `splits/{train,val,test}.json` (360/70/70 pairs = 720/140/140 videos) | **Train/val/test** (FaceShifter: zero-shot eval) |
| Celeb-DF v2 | `Caleb DF (V2)/` | 518 test videos (178 real, 340 fake) + list file (**label 1 = real, 0 = fake in the list**) | Zero-shot |
| DFDC | `DFDC/dfdc_train_part_0X/dfdc_train_part_X/` | 2,267 videos (826 real, 1,441 fake) + `metadata.json` | Zero-shot |
| DFDCP | `deepfake-benchmark-dfdcp/` | 654 test folders (424 fake, 230 real); 256x256 pre-cropped frames; `dataset.json` | Zero-shot |
| DFD | `DFD/` | 3,068 fake, 364 real; c23 (verified byte-identical to FF++ copy) | Zero-shot |
| WildDeepfake | `Wild deepfake/test/{fake,real}` | 3,398 fake + 3,370 real, 224x224 pre-cropped | Zero-shot (grouping to be verified) |
| DF40 | `DF40/DF40 test/<method>/...` + `DF40/Celeb-DF-v2_real_data_for_DF40/` | 12 methods; real frames 256x256 (18,650 Celeb + 9,524 YouTube) | Cross-generator |
| FFHQ | `FFHQ/` | 3,000 images 512x512 | Held-out aligned diffusion test |
| keep lists | `data/keep_lists/*.csv` | DFDC, DFDCP, Celeb-DF selections | Reproducibility |

DF40 resolution status (real vs fake):
- **Matched:** `DiT`, `StyleGANXL`, `simswap`, `sadtalker`, `deepfacelab` (256 vs 256), `whichfaceisreal` (1024 vs 1024).
- **Mismatched (leak risk):** `pixart` (1024 vs 256), `sd2.1` (512 vs 256), `MidJourney` (1024 vs 256), `styleclip` (1024 vs 178x218), `CollabDiff` (512 vs 178x218), `heygen` (256 vs 512).
- In `sd2.1/cdf`, folders `Celeb-real` and `YouTube-real` hold the **fake** images (named after their source real videos).

---

## 3. Step-by-step execution

Every step lists: **Do**, **Output**, **Check**, **Why**.

### Step 0. Environment and health [partly exists]
- **Do:** use Python 3.11 (`C:\Users\...\Python311`, torch 2.5.1+cu121, open_clip 3.3.0 present). Install: `pip install insightface diffusers` (onnxruntime present). Download CLIP ViT-B/16 weights. Fix the failing smoke test `tests/test_smoke.py` (it gave 0.69 where it needs > 0.8; it passed earlier, so find the source of randomness: dataset augmentation uses Python `random`, DataLoader workers, label-balance in tiny validation set).
- **Output:** `pytest tests -q` all green; `scripts/benchmark_throughput.py` **[to write]** prints img/s and peak VRAM for ViT-B/16 and ViT-L/14 with bf16 + gradient checkpointing.
- **Check:** ViT-B/16 trains at a usable speed; decide how many ViT-L runs are feasible. If ViT-L is too slow, rent a GPU for final runs only.
- **Why:** a broken test or an untested speed assumption would invalidate weeks of work.

### Step 1. Data audit [to write: `scripts/00_audit_data.py`]
- **Do:** count files per dataset, decode a random sample of videos/images, record resolutions, write `data/audit_report.json`.
- **Check:** counts match Section 2; zero unreadable samples.
- **Why:** catch broken downloads before processing.

### Step 2. Video lists [to write: `scripts/01_make_lists.py`]
Create one CSV per dataset with: `path, video_id, source_video_id, label, method, category, split, compression`.
**All `video_id` and `source_video_id` values must be namespaced with the dataset name** (for example `ffpp_000`, `dfd_01`, `dfdc_abcdef`) so that IDs from different datasets can never collide in leakage checks or paired sampling.
- **FF++:** read `splits/{train,val,test}.json` (each entry is an ID pair `[a, b]`). For every ID in a split: real = `original/<id>.mp4` (label 0, `source_video_id = id`). For every pair and method `m`: fakes `m/a_b.mp4` and `m/b_a.mp4` (label 1; for file `x_y.mp4` the face is swapped onto target video `x`, so `source_video_id = x`). Training methods: Deepfakes, Face2Face, FaceSwap, NeuralTextures. FaceShifter: test-split zero-shot eval only. Category: `fs` for Deepfakes/FaceSwap/FaceShifter, `fr` for Face2Face/NeuralTextures.
- **Celeb-DF:** the list file; **label column is 1 = real, 0 = fake** (invert to our 0 = real). Split `test`.
- **DFDC:** `data/keep_lists/dfdc_keep.csv` + each part's `metadata.json`. Fake `source_video_id` = its `original`; real = itself.
- **DFD:** manipulated = fake, original sequences = real. Split `test`.
- **Why:** one schema for everything lets all splits, controls and probes be derived from data, not from folder names. Pairing by target video is what makes "same-source" batches possible.

### Step 3. Face extraction [to write: `scripts/02_extract_faces.py`]
- **Do:** for each video, take **32 uniformly spaced frames**; detect faces with RetinaFace (insightface `buffalo_l`); keep the largest face; 5-point similarity alignment; **1.3x margin**; resize **224x224**; save **lossless PNG** at `data/processed/<dataset>/<video_id>/<frame_idx>.png`. Rejection-only filter: **face shorter side < 80 px only**. A sharpness (Laplacian) filter was tried in the pilot and **disabled**, because it rejected 8.1% of DFDC fake frames but only 1.4% of real ones (label-correlated selection); sharpness is still logged. Faces whose eye-line angle exceeds 45 degrees (profile views, unreliable landmarks) are cropped **without rotation** (`--max_roll 45`). **No quality-based frame selection.** `manifest_part.csv` records original frame size, `compression`, detector score, face size, sharpness and roll angle; `extract_log.csv` records per-video rejection counts. Implementation: `scripts/02_extract_faces.py` (GPU RetinaFace, resumable), crop geometry in `src/saneclip/data/faces.py` (unit-tested), `scripts/visual_check.py` for contact sheets.
- **Check:** run on about 50 videos per dataset first; inspect crops visually (`scripts/visual_check.py` **[to write]**: contact sheet of random crops per dataset/class). Log detection-failure rate per dataset.
- **Why:** identical preprocessing for train and test removes preprocessing shortcuts; matching DeepfakeBench/GenD parameters keeps baselines comparable; selection by quality would re-introduce the shortcuts we are trying to measure.

### Step 4. Pre-cropped datasets [to write: `scripts/03_ingest_precropped.py`]
- **DFDCP:** use `dataset.json` entries with `set == "test"` whose frames exist on disk (654); take up to 32 frames per video from `frames/<stem>/`. Frames are already 256x256 face crops: **do not re-detect**, resize to 224 with the same interpolation as Step 3.
- **WildDeepfake test:** images are already 224x224 and named `<a>_<b>.png`. The first token has 81 distinct values for fake and 93 for real; we cannot confirm these are true video IDs, so use `video_id = wild_<label>_<a>` as an **approximate** grouping, make **frame-level AUROC the primary metric** for this dataset, and flag video-level numbers as approximate.
- **DF40:** per method, build lists from the folder layout (Section 2). Cap at about 2,000 images per class per method with a **fixed seed**; save the chosen list. Real images: for `cdf` fakes use `Celeb-DF-v2_real_data_for_DF40` frames; for test-only methods use their own `real` folders. Category from method: `efs_diffusion` (`sd2.1`, `pixart`, `DiT`, `MidJourney`, `whichfaceisreal`), `efs_gan` (`StyleGANXL`), `fs` (`simswap`, `deepfacelab`), `fr` (`sadtalker`, `heygen`), `fe` (`styleclip`, `CollabDiff`).
- **Matched-resolution variant:** produce a second copy of every DF40 image by `INTER_AREA` downsampling to **128x128**, then bicubic up to 224. Every image then has the same effective resolution. Report results on both the original and matched variants.
- **Why:** DF40's own paper warns that a real/fake resolution gap can invert AUC; six of our twelve methods have exactly that problem.

### Step 5. Reconstruction negatives and aligned benchmark [to write: `scripts/04_make_recon.py`] [to download: VAEs]
- **Training negatives:** take FF++ **train-split real crops**, encode and decode through the SD-1.5 VAE (`stabilityai/sd-vae-ft-mse`; confirm the exact repo name) with **no denoising**; save PNG at the same size; label fake, `category = recon`, **same `source_video_id` as the real original** so they pair.
- **Aligned test set:** FFHQ 3,000 images (held out, never used in training) through the **SDXL VAE** (confirm repo name, e.g. `stabilityai/sdxl-vae`); process real and reconstruction through the identical pipeline.
- **Check:** pixel-wise difference images, mean-absolute-difference histogram; real and recon must have identical size and format.
- **Why:** real and fake share content, size and format, so only the decoder fingerprint remains; using a different VAE at test time shows cross-decoder generalization.

### Step 6. Identity embeddings [to write: `scripts/05_identity.py`]
- **Do:** ArcFace embedding (512-d) of every training crop; **fit PCA (64-d) on train crops only**; cache `data/identity_pca64.npz` (`paths, vecs, ok`).
- **Check:** recognition rate; same-identity crops cluster.
- **Why:** the identity concept must come from the pixels shown (a swap carries the swapped-in identity); fitting PCA on train only prevents test leakage.

### Step 7. Manifests, leakage and source-only controls (E1) [to write: `scripts/06_build_manifest.py`, `scripts/07_source_only_control.py`]
- **Do:** concatenate all `manifest_part.csv`; run `validate()` and `check_leakage()` [exist in `src/saneclip/data/manifest.py`]; add `phash` via `imagehash` and check duplicates across splits/datasets; write `data/manifests/{train_val,eval_<dataset>}.csv`. Run the source-only control on **every** benchmark and on each DF40 method (original and matched).
- **Check:** build refuses to write if any check fails; source-only AUROC near 0.5 = clean, above about 0.7 = leaky (report with caveat or fix).
- **Why:** this is the main defence against the confounds that sink most deepfake papers.

### Step 8. Baselines (E0, Phase P2) [to write: `scripts/10_run_baselines.py` wrappers]
- **Do:** (a) reproduce the GenD recipe with our own code (`configs/base.yaml` with `erasure.enabled=false`, `data.paired_frac=0`); (b) UnivFD-style linear probe and kNN on frozen CLIP features; (c) Effort, Forensics Adapter, SBI, Xception through DeepfakeBench using the same manifests/crops and seeds (use official code/weights).
- **Gate:** within about 2 AUROC of published numbers. If not, fix the pipeline before anything else.
- **Why:** credibility; also tells us how much room is left.

### Step 9. Train SANE-CLIP [exists: `scripts/train.py`, `src/saneclip/engine.py`]
- **Config (`configs/base.yaml`):** Adam (0.9, 0.999), no weight decay; LR warm-up 1e-5 to 3e-4 over 1 epoch, cosine to 1e-5; about 20 epochs; effective batch 128 (micro-batch 8-16, accumulation); loss weights alpha 0.1, beta 0.5; bf16; gradient checkpointing. Paired fraction 0.5; recon fraction 0.2; augmentation JPEG 40-100 (p 0.5), resize 0.4-1.0 (p 0.3), blur (p 0.1).
- **Erasure:** refit every epoch from a 4,096-sample forward pass under training augmentation; class-conditional (centre within real/fake).
- **Selection:** best FF++ validation video AUROC; operating threshold at 5% FPR on FF++ validation only (saved in `train_log.json`).
- **Run plan:** development on ViT-B/16, seeds 0-4; final ViT-L/14, seeds 0-2.
- **Run:** `python scripts/train.py --config configs/base.yaml --out outputs/<run> --set train.seed=1`.
- **Why:** FF++ is the standard training set, so zero-shot results are comparable with published work.

### Step 10. Ablation ladder and backbone zoo (E3, E9)
Run, same seeds each:
1. Base (GenD recipe).
2. + same-source pairing.
3. + reconstruction negatives.
4. + identity erasure.
5. + compression/resolution erasure.
6. + class-conditional erasure.
Also: alternate backbones (DINOv3, PE-core), optional fusion.
- **Why:** shows what each component contributes; any step without a consistent gain is removed from the final method.

### Step 11. Temporal head (E10) [to write]
- **Do:** after the frame model is trained, extract the 32 frame embeddings per video once; train the attention-pooling head on FF++ train, select on FF++ val; compare with mean pooling.
- **Why:** frame averaging is a stated limitation of the base recipe; training a small head on frozen embeddings costs minutes, not days.

### Step 12. Evaluation (E2) [exists: `scripts/evaluate.py`; extend]
- **Do:** evaluate every checkpoint on every manifest; save predictions. Metrics: video-level AUROC (primary), frame-level AUROC, EER, TPR at 1% and 5% FPR, AP; confusion matrices only at the source-validation threshold (appendix).
- **Statistics:** bootstrap 95% CI resampling **videos**; seed mean +/- std; paired bootstrap or DeLong against the strongest baseline; Holm correction across datasets.
- **Reporting rules:** per-dataset real/fake counts always shown; DF40 reported per method, original and matched; averages only over independent datasets (Celeb-DF v2 and DF40 `cdf` share the same real videos and identities, so do not double-count them).

### Step 13. Mechanism (E4) [exists: `src/saneclip/probes.py`; to write script]
- **Do:** on held-out frozen features (before vs after erasure), train linear and MLP probes for: identity (ArcFace cluster ID on held-out identities), JPEG-quality bucket, resize bucket, dataset-of-origin; compute ArcFace retrieval mAP. Relate probe drop to AUROC gain across seeds and ablation variants (correlation plot).
- **Why:** this converts "it works" into "it works because nuisance information was removed".

### Step 14. Controls (E5)
- Random-concept erasure (same dimension), shuffled-identity erasure, erasure-only, alignment-only, GRL baseline using ArcFace identity.
- **Pass condition:** every control is worse than true erasure on the hard sets; otherwise the gain is generic regularisation and must be reported as such.

### Step 15. Robustness and operating point (E6, E7)
- JPEG sweep, blur, resize, noise, H.264 recompression (c23/c40 re-encode via OpenCV/ffmpeg if available); calibration (ECE) and TPR at fixed FPR with the source-validation threshold.

### Step 16. Efficiency and explainability (E8, E11)
- Trainable parameters, latency, memory; attention/Grad-CAM examples and failure-case gallery (kept short).

### Step 17. Reporting [to write: `scripts/20_make_tables.py`]
- One script reads saved predictions and produces **all** tables and figures (no hand-typed numbers).
- Tables: T1 main zero-shot results; T2 DF40 per method (original/matched, with source-only AUROC); T3 ablation ladder; T4 probes; T5 controls; T6 robustness; T7 efficiency; T8 baseline reproduction check.

### Step 18. Release and paper
- Release: code, configs, split files, keep lists, aligned benchmark, evaluation scripts, seeds, README with exact commands.
- Paper: Introduction, Related work (50+ references including 2024-2026), Method, Protocol, Results, Discussion and limitations (linear-only erasure, face-detector dependence, demographic bias not evaluated, adversarial robustness not evaluated), Ethics/data statement (DF40 is CC BY-NC 4.0; record all licences), Reproducibility.

---

## 4. Phases and experiment register (execution order)

The 18 steps in Section 3 are grouped into 8 phases. Experiments have fixed IDs (E0 to E11) used everywhere in this document, in configs, in output folders (`outputs/E3_ablation/...`) and in the paper. **Never start a phase before its gate passes.**

### 4.1 Phase overview
| Phase | Name | Steps | Experiments | Gate to leave the phase |
|---|---|---|---|---|
| P0 | Setup and health | 0, 1 | none | Tests green; audit report has zero unreadable samples; throughput measured |
| P1 | Data preparation | 2 to 7 | E1 | Manifests build without leakage errors; crops visually checked; source-only AUROC recorded for every benchmark |
| P2 | Baseline reproduction | 8 | E0 | GenD-recipe reproduction within about 2 AUROC of the published number |
| P3 | Method development (ViT-B/16) | 9 to 11 | E3, E9, E10 | At least one component shows a consistent gain over the base recipe across 5 seeds |
| P4 | Main evaluation | 12 | E2, E7 | Main table complete for all datasets with CIs and paired tests |
| P5 | Mechanism and controls | 13, 14 | E4, E5 | Controls worse than true erasure; probe-versus-AUROC relation computed |
| P6 | Robustness, efficiency, explainability | 15, 16 | E6, E8, E11 | All curves/tables generated from saved predictions |
| P7 | Final runs, reporting, release | 17, 18 | final ViT-L/14 versions of E2 to E5 (3 seeds) | Tables regenerate from one script; code and splits released |

Final claims are made on ViT-L/14. ViT-B/16 is for development and multi-seed ablations. Step texts that say "E-temporal" mean E10, and "explainability" means E11.

### 4.2 Experiment register (in execution order)

**E1. Source-only control (run in P1, before any model is trained)**
- Question: is each benchmark leaky (can trivial source statistics separate real from fake)?
- Runs: every benchmark and every DF40 method, in both the original and the 128-px matched variant. Features: original size, colour statistics, high-frequency energy, 8-px block strength. Video-grouped 5-fold cross-validation.
- Inputs: `data/manifests/eval_*.csv`. Output: `outputs/E1_source_only/source_only.csv`.
- Decision rule: AUROC near 0.5 = clean; above about 0.7 = leaky (report with caveat, or use the matched variant only).
- Depends on: Step 7.

**E0. Baseline reproduction (P2)**
- Question: can we reproduce published baselines on our data and preprocessing?
- Runs: (a) our GenD-recipe run (`erasure.enabled=false`, `data.paired_frac=0`, `data.recon_frac=0`); (b) UnivFD-style CLIP linear probe and kNN; (c) Effort, Forensics Adapter, SBI, Xception via DeepfakeBench; (d) video detector (TALL or X-CLIP) if time allows. Same manifests and seeds.
- Output: `outputs/E0_baselines/<method>/`, table T8 (reproduction check).
- Gate: GenD-recipe result within about 2 AUROC of the published Celeb-DF v2 and DFDC numbers. If not, fix preprocessing and training before continuing.
- Depends on: P1.

**E3. Ablation ladder (P3, ViT-B/16, seeds 0 to 4)**
- Question: what does each component add?
- Runs, in order, each with the same seeds:
  1. A0: base recipe (same as E0 a)
  2. A1: + same-source pairing (`paired_frac=0.5`)
  3. A2: + reconstruction negatives (`recon_frac=0.2`)
  4. A3: + identity erasure
  5. A4: + compression and resolution erasure
  6. A5: + class-conditional erasure (the full method)
- Output: `outputs/E3_ablation/A0..A5/seed*/`, table T3.
- Rule: any step without a consistent gain across seeds is removed from the final method.
- Depends on: E0 passed.

**E9. Backbone zoo and fusion (P3, ViT-B/16 where possible)**
- Question: is the method tied to one encoder?
- Runs: full method on CLIP ViT-B/16 (default), DINOv3, PE-core (check availability and licence); optional concatenated CLIP + DINOv3 erased embeddings.
- Output: `outputs/E9_backbones/`. Depends on: E3 (so the full method is fixed).

**E10. Temporal head (P3)**
- Question: does attention pooling over the 32 frame embeddings beat mean pooling?
- Runs: extract frozen frame embeddings once per checkpoint; train the pooling head on FF++ train, select on FF++ val; evaluate on all video datasets; 5 seeds.
- Output: `outputs/E10_temporal/`. Depends on: E3.

**E2. Main zero-shot comparison (P4)**
- Question: does the final method beat the baselines on the hard sets?
- Runs: final method and all baselines on FF++ test (sanity), Celeb-DF v2, DFDC, DFDCP, DFD, FaceShifter, WildDeepfake, DF40 methods (original and matched), aligned diffusion test.
- Metrics: video AUROC (primary), frame AUROC, EER, TPR at 1% and 5% FPR, AP. Video-level bootstrap CIs, paired tests, Holm correction.
- Output: tables T1 and T2. Depends on: E3, E9, E10 decided.

**E7. Operating point and calibration (P4)**
- Runs: ECE, TPR at fixed FPR using the threshold fixed on FF++ validation only; no target-domain tuning.
- Output: table T7. Depends on: E2.

**E4. Mechanism probes (P5)**
- Question: is nuisance information actually removed, and does that explain the gain?
- Runs: on held-out frozen features before and after erasure, train linear and MLP probes for identity (held-out identities), JPEG-quality bucket, resize bucket, dataset-of-origin; ArcFace retrieval mAP; plot probe drop versus AUROC gain across seeds and ablation variants.
- Output: table T4 and the correlation figure. Depends on: E3 checkpoints.

**E5. Controls (P5)**
- Runs: random-concept erasure (same dimension), shuffled-identity erasure, erasure-only, alignment-only, GRL baseline with ArcFace identity. 5 seeds on ViT-B/16.
- Pass condition: every control is worse than true erasure on the hard sets; otherwise the gain is generic regularisation and must be reported that way.
- Output: table T5. Depends on: E3.

**E6. Robustness (P6)**
- Runs: JPEG sweep (quality 95 to 30), Gaussian blur, down-up resize, noise, H.264 re-encode (c23 and c40).
- Output: degradation curves, table T6. Depends on: E2.

**E8. Efficiency (P6)**
- Runs: trainable parameters, latency, peak memory at batch 1 and 32.
- Output: table T7b. Depends on: final model.

**E11. Explainability and failure cases (P6)**
- Runs: attention or Grad-CAM examples per dataset; gallery of the highest-confidence errors.
- Output: figures only; keep it short. Depends on: E2.

**P7 final runs**
- Repeat E2, E4 and E5 for the final configuration on CLIP ViT-L/14 with seeds 0 to 2; run the final E9 on any alternate backbone that fits; regenerate all tables with `scripts/20_make_tables.py`.

### 4.3 Dependency order (what blocks what)
```
P0 -> P1 (Steps 2-7, E1) -> P2 (E0) --Gate--> P3 (E3 -> E9, E10) --Gate--> P4 (E2 -> E7)
                                                                   \-> P5 (E4, E5)  (needs E3 checkpoints)
P4 -> P6 (E6, E8, E11) -> P7 (ViT-L finals, tables, release)
```
E4 and E5 can run in parallel with P4 once E3 checkpoints exist.

### 4.4 Compute budget (measured on the RTX 4060 in Phase 0; model forward+backward only, data loading not included)
| Model | Micro-batch | Throughput | Peak VRAM |
|---|---|---|---|
| CLIP ViT-B/16, LayerNorm-only, bf16, grad checkpointing | 64 | about 152 img/s | 1.0 GiB |
| CLIP ViT-L/14, same settings | 64 | about 38 img/s | 2.7 GiB |

With the default recipe (200 steps of 128 images = 25,600 images per epoch, 20 epochs = 512,000 images per run) this is roughly 1 hour per ViT-B/16 run and 3.5 to 4 hours per ViT-L/14 run if data loading keeps up. That puts the 5-seed ViT-B ablations (E3 and E5) at several days of compute in total and the 3-seed ViT-L final runs at about half a day each seed set. If PNG decoding and augmentation turn out to be the bottleneck, add DataLoader workers or cache decoded crops. ViT-B/16 runs are the bulk: E3 (6 variants), E5 (about 5 controls) and E9 each use 5 seeds. ViT-L/14 is run only in P7 (3 seeds). E4, E6, E7, E8, E10 and E11 reuse trained checkpoints or cached features and are cheap.

### 4.5 Decision gates in plain words
- After E0: can't reproduce the published baseline, stop and fix the pipeline.
- After E3: nothing beats the plain recipe, switch to the diagnostic and benchmark paper.
- After E4/E5: probes drop but AUROC does not improve, or controls match true erasure, change the claim to "nuisance leakage is measurable but is not the bottleneck" or "gain is regularisation".
- After E2: no consistent win on the hard sets with 3 or more seeds, target a lower-tier Q1 journal or a workshop.

---

## 5. Project layout (target)
```
SANE-CLIP/
  configs/            base.yaml + per-experiment overrides
  docs/               MASTER_PIPELINE.md, Q1_Paper_Blueprint.md
  Datasets/           raw data (read-only)
  data/               keep_lists/, processed/, manifests/, identity_pca64.npz, audit_report.json
  scripts/            00..07 data steps, 10 baselines, train.py, evaluate.py, 20 reporting
  src/saneclip/       erasure, models, losses, metrics, probes, engine, data/{manifest,sampler,dataset}
  tests/              erasure maths, metrics, manifest/leakage, sampler, CPU smoke test
  outputs/            runs/<name>/{best.pt, config_resolved.yaml, train_log.json, eval_*.json, preds_*.csv}
```

## 6. Timeline (about 18 weeks, one GPU)
| Weeks | Work |
|---|---|
| 1 | Steps 0-1; novelty search; install packages; throughput benchmark; fix smoke test |
| 2-4 | Steps 2-7: lists, extraction, pre-cropped ingest, reconstruction, identity, manifests, source-only controls |
| 4-6 | Step 8: baseline reproduction (**Gate 1**) |
| 6-12 | Steps 9-11 on ViT-B, 5 seeds (**Gate 2** at week 12) |
| 12-15 | Steps 12-16 and ViT-L final runs, 3 seeds |
| 15-18 | Steps 17-18: tables, writing, internal review, release |

## 7. Risks and responses
| Risk | Response |
|---|---|
| Baseline cannot be reproduced | Fix preprocessing/training before any new method work |
| Plain recipe already matches SANE-CLIP | Publish the diagnostic + benchmark paper |
| Probes drop but AUROC does not improve | Report it; conclude nuisance leakage is not the bottleneck |
| DF40 mismatched-resolution methods stay leaky after matching | Report original and matched variants, flag as unreliable |
| ViT-L too slow on 8 GB | ViT-B for ablations; rented GPU for final runs |
| Prior work already combined these ideas | Repeat literature search; adjust claims |
| Face detector fails on some datasets | Log failure rate; report per dataset |

## 8. Audit log

### 2026-10-07 pre-execution audit (corrections made to this document)
1. **Dataset-of-origin cannot be an erasure target.** Training uses one source dataset (FF++), so its one-hot is constant and is dropped automatically. It is now a probe-only concept (Step 13); nuisance Z = ArcFace-PCA, JPEG quality, resize factor. Ablation step A4 was renamed accordingly.
2. **IDs must be namespaced per dataset** (`ffpp_000`, `dfd_01`, ...) so leakage checks and paired sampling cannot confuse datasets.
3. **Smoke test was weak, not the code:** the model was created before the seed was set and the learning rate was too small for a frozen random backbone. Fixed (seeded init, larger LR); 12 of 12 tests pass 3 of 3 runs.
4. **WildDeepfake grouping unknown:** frame-level AUROC is primary for that dataset.
5. **Compression of the standalone DFD is c23** (byte-identical to the FF++ copy for the 1,000 shared videos).
6. **FF++ official splits are present and valid** (720 / 140 / 140 videos, disjoint, all referenced files exist).

### Phase 0 environment notes
- `insightface` 2.1 and `diffusers` 0.32.2 installed (diffusers pinned because newer releases need torch 2.6 or later); `huggingface-hub` pinned below 1.0 for `transformers`.
- A TensorFlow 2.13 install on this machine breaks `transformers` imports; `src/saneclip/__init__.py` sets `USE_TF=0` so the project ignores it.
- **GPU face detection works.** `onnxruntime-gpu` 1.23.2 is installed (the newest, 1.30, is built for CUDA 13 and cannot load with torch's CUDA 12.1, so it was replaced). `import torch` must come before `onnxruntime` so torch's CUDA/cuDNN DLLs are used. Measured on 80 real FF++ frames (1280x720), all five `buffalo_l` modules: **GPU 41 frames/s (24 ms/frame) vs CPU 5.8 frames/s (173 ms/frame)**, faces found in 80/80 frames. About 363,000 frames in Step 3 is therefore roughly 2.5 hours on GPU with all modules, less with detection only. The `buffalo_l` pack (about 280 MB) is cached in `~/.insightface/models/buffalo_l`.
- CLIP ViT-L/14 loads from the local cache (`~/.cache/clip/ViT-L-14.pt`). CLIP ViT-B/16 weights are not downloaded yet (needed from Phase 3).

---

## 9. Execution status and next actions

**Phase P0: DONE (2026-10-07).** Tests green (12 of 12, repeated); `insightface` and `diffusers` installed; throughput measured (Section 4.4); `scripts/00_audit_data.py` ran with zero problems (`data/audit_report.json`).

**Phase P1 (data preparation): Step 2 DONE (2026-10-07).** `scripts/01_make_lists.py` wrote `data/lists/{ffpp,celebdf,dfdc,dfd}.csv` (5,140 / 518 / 2,267 / 3,432 videos) with namespaced IDs; all paths exist, no duplicates, no source video spans two splits. FF++: train 720 real + 2,880 fake, val 140 + 560, test 140 + 700 (FaceShifter in test only). Same-source pairing coverage is 100% for FF++, DFDC and DFD; Celeb-DF fakes cannot be paired to a specific real video (evaluation only).

**Step 3 DONE (2026-10-07), face extraction for the four video datasets.** 347,217 crops in `data/processed/` (25 GB), 1.5 hours on the GPU:

| Dataset | Videos | Crops | Kept frames (real / fake) |
|---|---|---|---|
| FF++ | 5,140 | 153,167 | train 93.3% / 93.3%, val 94.1% / 94.0%, test 91.4% / 91.5% |
| Celeb-DF v2 | 518 | 16,095 | 95.1% / 98.1% |
| DFDC | 2,267 | 70,579 | 97.1% / 97.4% |
| DFD | 3,432 | 107,376 | 92.6% / 98.8% |

Checks: every video is in the log, every sampled file exists, no decoding shortfalls, no frame had zero detections (the only rejections are faces under 80 px). Contact sheets were inspected for all four datasets. Known consequences: about 5% of FF++ videos (194 train, 31 val, 57 test) have no crop at all because their faces are under 80 px; these videos simply have no rows (sampler pairs only sources that have both a real and a fake crop). DFD crops with |roll| > 45 degrees: 6.2% (cropped unrotated). Rejection rates for DFD and Celeb-DF differ between real and fake because they are different videos; re-check per-label balance in the final manifests (Step 7).
The two pilot folders `data/processed_pilot` and `data/processed_pilot2` (0.6 GB) are temporary and can be deleted.

**Step 4 DONE (2026-10-07), pre-cropped ingest** (`scripts/03_ingest_precropped.py`). All images are 224x224 PNG under `data/processed/`, with a `manifest_part.csv` per set:

| Set | Content | Rows |
|---|---|---|
| DFDCP | 654 test videos (424 fake, 230 real), up to 32 frames each | 17,222 |
| WildDeepfake test | 3,398 fake + 3,370 real images (approximate grouping by first filename token) | 6,768 |
| DF40, std variant (`df40_<method>`) | 12 methods, at most 2,000 fake and 2,000 real per method, seeded | 39,788 |
| DF40, matched variant (`df40m_<method>`) | same images shrunk to 128 px then enlarged to 224 | 39,778 |

Selection saved in `data/lists/df40_selected.csv`; 5 empty (zero-byte) MidJourney source files are skipped and listed in `data/lists/df40_unreadable.txt` (MidJourney: 630 fake instead of 635). DF40 `cdf` methods share one real set of 2,000 Celeb-DF frames; test-only methods use their own reals. `whichfaceisreal` is categorised `efs_gan` on the assumption that it serves StyleGAN faces (verify against the DF40 paper). Non-square 178x218 images are centre-cropped to a square before resizing.

Bugs found and fixed during this step: (1) `method_A` and `method_B` of DFDCP contain two identically named fake videos, whose frames overwrote each other; video IDs and folders now include the subset (654 distinct videos). (2) Some DF40 filenames push the path over the Windows 260-character limit and `cv2.imread` fails on them; reads and writes now use the `\\?\` form with short hashed filenames. (3) `cv2.imwrite` fails silently, so writes are now verified. A full check confirmed all 347,217 Step 3 crops and all 79,566 DF40 rows exist.

Leaks still present after matching (to be quantified by E1, not assumed gone): file type (real `jpg`/`jpeg` vs fake `png` in CollabDiff, MidJourney, whichfaceisreal) and sharpness (median Laplacian variance real vs fake, std variant: heygen 334 vs 157, whichfaceisreal 492 vs 365, MidJourney 429 vs 484, deepfacelab 58 vs 35; matched variant narrows some gaps but not all).

**Step 5 DONE (2026-10-07), reconstruction negatives** (`scripts/04_make_recon.py`; VAEs `stabilityai/sd-vae-ft-mse` and `stabilityai/sdxl-vae` downloaded, deterministic latent mean, no denoising):
- Training negatives: 21,507 crops, the FF++ train-split real crops through the SD-1.5 VAE at 224 px; they pair with their real original through the same `source_video_id`. Median PSNR 35.8 dB, mean absolute difference 2.8/255.
- Aligned benchmark (3,000 held-out FFHQ images, SDXL VAE, a different decoder than training): `aligned_224` (VAE at 224; PSNR 30.2 dB) and `aligned_512` (VAE at native 512, then both shrunk to 224; PSNR 36.1 dB, harder). Real and reconstruction have identical size and format. Reconstruction took about 2.5 h (SDXL at 512 in fp32) plus 1.9 h for the training negatives.
- Visual check (`data/visual_check/recon_real_recon_diff.png`): real and reconstruction look identical; the 8x difference maps show changes only in fine texture and edges.

**Step 7a DONE, manifests** (`scripts/06_build_manifest.py` -> `data/manifests/`): `train_val.csv` (150,085 rows: FF++ train+val plus recon) and 33 `eval_*.csv` manifests (FF++ test, FaceShifter, Celeb-DF, DFDC, DFD, DFDCP, Wild, aligned_224/512, and 12 DF40 methods in std and matched variants). All validation checks pass, every file exists, FF++ ids never span splits, and no evaluation crop is near-identical (<= 2 pHash bits) to a training crop (one DFDC crop at 4 bits is a different person with a similar composition; the threshold for a hard error is 2 bits). Train pairing: 682 train sources have a real crop, 681 also a manipulated fake and all 682 a reconstruction; 3 fake source ids have no real crop (their real video had no face of at least 80 px).

**Step 7b DONE, E1 source-only control** (`scripts/07_source_only_control.py` -> `outputs/E1_source_only/source_only.csv`). Gradient-boosted classifiers, video-source-grouped 5-fold CV, on (meta) original size and file type and (pixel) simple statistics of the 224 crop. Note a flaw found and fixed in the first run: grouping folds by `video_id` instead of `source_video_id` split real/fake twins across folds and produced AUROC far below 0.5.

| Set | meta AUROC | pixel AUROC | Verdict |
|---|---|---|---|
| FF++ test / FaceShifter | 0.62 / 0.51 | 0.53 / 0.60 | ok / suspicious-ok |
| Celeb-DF, DFD, DFDCP | 0.59 / 0.50 / 0.50 | 0.45 / 0.53 / 0.44 | ok |
| DFDC | 0.51 | 0.64 | suspicious |
| WildDeepfake | 0.50 | 0.86 | **leaky** (frame-level real vs fake differ in simple statistics) |
| aligned_224 / aligned_512 | 0.50 / 0.50 | 0.85 / 0.64 | fingerprint only: no metadata leak, the difference IS the decoder fingerprint |
| DF40 deepfacelab | 0.50 | 0.57 (matched 0.60) | ok |
| DF40 DiT, StyleGANXL, simswap, sadtalker | 0.50 | 0.82 to 0.95 (matched 0.78 to 0.87) | **leaky** |
| DF40 CollabDiff, MidJourney, heygen, pixart, sd2.1, styleclip | 1.00 | 0.92 to 0.99 (matched: heygen 0.67, others 0.93 to 0.98) | **leaky** (also metadata: size and file type) |
| DF40 whichfaceisreal | 1.00 | 0.83 (matched 0.84) | **leaky** |

Consequence for the paper: **11 of the 12 DF40 methods and WildDeepfake are source-confounded**: trivial statistics (no model) separate real from fake with AUROC 0.8 to 0.99, and the 128 px matched variant does not fix it (mostly it does not touch the compression/source differences). High AUROC on these sets cannot be read as forgery detection without this caveat; they must be reported next to their source-only AUROC (and a model should be compared with that baseline). The cleanest evidence we have is FF++, Celeb-DF, DFD, DFDCP, DFDC (suspicious but moderate) and the aligned benchmark. This is a substantive finding in its own right and supports the benchmark-and-diagnostic contribution.

**Step 6 DONE (2026-10-07), identity embeddings** (`scripts/05_identity.py`, 13 minutes on GPU): ArcFace (insightface buffalo_l, crops padded and re-detected) for all 129,028 training crops (FF++ train split + reconstruction negatives); `data/identity_arcface512.npz` (L2-normalised, float16) and `data/identity_pca64.npz` (PCA fit on training crops only; the 64 components explain only 42.3% of the embedding variance, so identity is spread across many directions and the eraser may need more than 64 if probes show leakage). 99.95% of crops had a detectable face (60 crops without; their vector is zero). Every training crop in `train_val.csv` has an embedding. Sanity checks: cosine between a real crop and its SD-VAE reconstruction 0.956 (reconstruction preserves identity, so identity is not a real-vs-recon cue); between two random real crops 0.008.
**Measured fact about FF++ that motivates identity erasure:** cosine between a real target video and the fake built on it is **0.19 (Deepfakes) and 0.28 (FaceSwap)**, i.e. the shown identity changes, but **0.73 (Face2Face) and 0.81 (NeuralTextures)**, where it does not. So for face-swap fakes in FF++ the identity shown differs from the paired real; an identity-aware shortcut is possible there and absent for reenactment.

**Phase P1 gate review (2026-10-07): PASSED with caveats.**
- Manifests build without leakage errors; crops visually checked; E1 source-only AUROC recorded for every set (Step 7b).
- Caveat 1: 11 of 12 DF40 methods and WildDeepfake are source-confounded (E1). They stay in the study but are always reported next to their source-only AUROC, and the clean sets (FF++, Celeb-DF, DFD, DFDCP, DFDC, aligned) carry the headline claims.
- Caveat 2: FF++ train sources have 5% videos with no crop; 3 fake sources lack a real crop.
- Temporary folders `data/processed_pilot` and `data/processed_pilot2` (0.6 GB) are still on disk and can be deleted.

**Phase P2 (E0, baseline reproduction): IN PROGRESS (2026-10-07).**

Tooling finished and tested (20 tests pass): `scripts/train.py` reads the final manifests and identity vectors, drops reconstruction rows when `recon_frac = 0`, and refuses to start on any manifest or leakage problem; `src/saneclip/data/sampler.py` draws reconstruction negatives only with probability `recon_frac`; `scripts/08_evaluate_all.py` evaluates a checkpoint on all 33 evaluation manifests (frame and video AUROC with video-level bootstrap CI, EER, TPR at fixed FPR, TPR/FPR at the threshold fixed on FF++ validation, and each set's source-only AUROC next to it); checkpoints now hold only the trainable parameters (about 1 MB instead of 1.2 GB) and training resumes automatically from `last.pt` (`train.max_minutes` pauses cleanly, exit code 3, because background jobs are limited to 2 hours); per-epoch validation uses a fixed subset of 200 FF++ validation videos, while the operating threshold uses the full validation set.

Measured on the RTX 4060 with real data loading: ViT-B/16 trains at 148 images/s (the data pipeline is not the bottleneck), validation at 287 images/s; ViT-L/14 about 35 images/s.

**Deviation from the published recipe, measured:** with unit-norm features and a plain linear head the logits grow slowly. In 400-step pilots (ViT-B/16, paired sampling, no erasure) validation video AUROC was 0.740 with logit scale 1 (plain head), **0.835 with scale 10** and 0.826 with scale 30. We therefore use a **fixed logit scale of 10** (`model.logit_scale`). Our schedule is also much shorter than the published one (12 epochs x 200 steps x 128 = 307,000 samples against about 2.3 million), so a gap to the published numbers is expected and must be reported as such.

**Gate E0:** ViT-L/14, paired sampling (paired fraction 0.5), no erasure, no reconstruction negatives, seed 0, 12 epochs. The published GenD result for CLIP ViT-L/14 is 96.0 AUROC on Celeb-DF v2 and 87.1 on DFDC; the gate is "within about 2 AUROC". If the shorter schedule misses it, the next steps are a longer schedule or reporting the reproduction as schedule-limited. An unpaired baseline (`paired_frac = 0`, the ablation base A0) comes after the gate.
**E0 RESULT (2026-10-07), ViT-L/14, paired sampling, no erasure, seed 0, 12 epochs x 200 steps:** FF++ validation video AUROC 0.9675 (full validation set 0.9737; operating threshold 0.364 at 5% FPR). Zero-shot, video-level AUROC with video-bootstrap 95% CI (`outputs/E0/L14_paired_seed0/eval/summary.csv`):

| Set | Frame AUROC | Video AUROC [95% CI] | EER | Source-only (pixel) | Published GenD (CLIP ViT-L/14) |
|---|---|---|---|---|---|
| FF++ test (4 methods) | 0.950 | 0.974 [0.962, 0.984] | 0.070 | 0.53 | n/a |
| FF++ FaceShifter | 0.789 | 0.862 [0.815, 0.902] | 0.222 | 0.60 | n/a |
| **Celeb-DF v2** (518 test videos) | 0.864 | **0.939** [0.917, 0.957] | 0.149 | 0.45 | **96.0** |
| DFDCP (654 videos) | 0.849 | 0.901 [0.876, 0.924] | 0.179 | 0.44 | n/a |
| **DFDC** (sample of 2,238 videos) | 0.797 | **0.870** [0.855, 0.884] | 0.220 | 0.64 | **87.1** |
| DFD | 0.885 | 0.939 [0.931, 0.947] | 0.129 | 0.53 | n/a |
| WildDeepfake (approximate video grouping) | 0.841 | 0.930 [0.890, 0.965] | 0.155 | 0.86 | n/a |
| aligned_224 (SDXL VAE, same pipeline as training) | 0.766 | 0.766 [0.754, 0.778] | 0.294 | 0.85 | n/a |
| aligned_512 (SDXL VAE at native 512, harder) | 0.581 | 0.581 [0.567, 0.595] | 0.445 | 0.64 | n/a |

**Gate E0: PASSED, with a borderline Celeb-DF.** DFDC 0.870 vs 0.871 published; Celeb-DF 0.939 vs 0.960 published (gap 2.1 points, our CI upper bound 0.957 is just under the published value). The published model is trained about 3.6 times longer (about 2.3 million samples against our 307,000) and the evaluation subsets differ (our Celeb-DF is the official 518-video test list, our DFDC a 2,238-video sample), so the reproduction is schedule-limited and reported as such. The pipeline (data, crops, pairing, evaluation) is therefore validated end to end.

**What E0 already shows for the paper:** the strong in-the-wild numbers are not explained by source leakage (the source-only AUROC of Celeb-DF, DFDCP, DFD is at or below 0.53); and the baseline is **weak on the aligned reconstruction benchmark** (0.77 at 224 px, 0.58 at native-512), which is exactly the case the reconstruction negatives (ablation A2) and nuisance erasure are meant to improve.

Timing facts: ViT-L/14 trains at 36 images/s with gradient checkpointing (a 12-epoch run takes about 2.7 hours plus evaluation); a first attempt without checkpointing ran at 2.9 images/s because activations spilled out of the 8 GB GPU, and cost 2.5 hours. `tests/test_models.py` proves that checkpointing leaves the loss and every gradient unchanged.

**Step 8 DONE (2026-10-08), baselines on identical crops and manifests** (T8: `scripts/20_make_t8.py` -> `outputs/tables/T8_baselines.md/.csv`). Video AUROC with video-bootstrap 95% CI, trained on FF++ only, all evaluated through the same crops, manifests and metrics (`src/saneclip/external_eval.py`):

| Model | FF++ test | FaceShifter | Celeb-DF | DFDCP | DFDC | Wild | aligned_224 | aligned_512 |
|---|---|---|---|---|---|---|---|---|
| **Ours E0 ViT-L/14, paired** | 0.974 | 0.862 | 0.939 [0.917, 0.957] | 0.901 | 0.870 [0.855, 0.884] | 0.930 | 0.766 | 0.581 |
| **Ours E0 ViT-L/14, unpaired** | 0.973 | 0.879 | 0.945 [0.925, 0.963] | 0.901 | 0.870 [0.855, 0.884] | 0.935 | 0.767 | 0.580 |
| Effort (official FF++ checkpoint) | 0.947 | 0.912 | 0.922 | 0.860 | 0.826 | 0.909 | 0.715 | 0.566 |
| Forensics Adapter (official FF++ checkpoint) | 0.959 | 0.775 | 0.936 | 0.922 | 0.858 | 0.884 | 0.599 | 0.585 |
| UnivFD-style, frozen CLIP + linear probe | 0.890 | 0.813 | 0.771 | 0.729 | 0.688 | 0.811 | 0.509 | 0.532 |
| UnivFD-style, frozen CLIP + kNN | 0.761 | 0.708 | 0.629 | 0.559 | 0.605 | 0.657 | 0.530 | 0.507 |
| SBI (official FFc23 weights) | 0.867 | 0.747 | 0.850 | 0.855 | 0.773 | 0.786 | 0.580 | 0.559 |
| Xception (DeepfakeBench FF++ checkpoint) | 0.984 | 0.552 | 0.808 | 0.735 | 0.677 | 0.816 | 0.575 | 0.532 |
| *Published, Celeb-DF / DFDC (authors' own pipelines)* | n/a | n/a | GenD 0.960, Effort 0.956, ForAda 0.957 | n/a | GenD 0.871, Effort 0.843, ForAda 0.872 | n/a | n/a | n/a |
| *Source-only AUROC (E1)* | 0.53 | 0.60 | 0.45 | 0.44 | 0.64 | 0.86 | 0.85 | 0.64 |

All the external models run the authors' own unmodified architecture code and their released FF++-trained weights (Effort: Google Drive checkpoint plus the Hugging Face CLIP ViT-L/14; Forensics Adapter: official checkpoint, input resized to its native 256 px; SBI: `FFc23` weights, RGB in [0, 1] at 380 px; Xception: DeepfakeBench release). Every checkpoint key matched (the only "missing" keys are Effort's loss-only `S_r/U_r/V_r`). They are evaluated on OUR 224 px crops, not their own preprocessing, so numbers are lower than published for SBI (Celeb-DF 0.850 vs 0.932 published) and Effort (0.922 vs 0.956): "official weights on our preprocessing". The video detector (TALL / X-CLIP) was not run (optional).

What T8 shows: (1) our simple LayerNorm-tuned ViT-L/14 baseline matches or beats every published detector on our crops on 6 of 8 sets (Effort wins FaceShifter, Forensics Adapter DFDCP and SBI/Xception are lower elsewhere); the Xception is best in-domain (0.984) and collapses on FaceShifter (0.552). (2) **Pairing makes no difference in our setting** (paired vs unpaired ViT-L: Celeb-DF 0.939 vs 0.945, DFDC 0.870 both, aligned sets identical within CI). This differs from the published +4.7 mean AUROC for paired data: in FF++ our "unpaired" sampler already draws reals and fakes from the same pool of source videos, whereas the published unpaired setting uses unrelated real and fake videos, so the finding is specific to the definition and must be stated precisely. (3) Every model, including ours, is near chance on the aligned reconstruction benchmark (best 0.77 at 224 px, 0.58-0.59 at native 512), and simple pixel statistics alone reach 0.85 at 224 px: that benchmark is where a method that targets decoder fingerprints and source cues has the most room. (4) The frozen CLIP probe is far weaker than the fine-tuned models (Celeb-DF 0.771), as expected.

Other facts recorded during Step 8: each baseline run needs one heavy job at a time because the machine has only 15 GB of RAM (two jobs at once crashed an evaluation with a Windows paging-file error); our E0 model was also evaluated on all 24 DF40 manifests (`outputs/E0/L14_paired_seed0/eval`): on the clean `deepfacelab` it reaches 0.979, while the high scores on `sd2.1`, `pixart` and `StyleGANXL` (0.95 to 0.99) equal their source-only AUROC and cannot be read as forgery detection.

**Phase P2 (E0): COMPLETE** (our reproduction passed its gate; all baselines except the optional video detector done).

**Step 9 tooling DONE and verified on real data (2026-10-08).**
- `erasure.nuisance` now selects which concepts the eraser removes (any of identity | compression | resolution), so ladder variants A3 (identity) and A4 (identity + compression + resolution) are one config switch; requesting a concept the data does not carry is an error (no silent skipping).
- First real-data erasure run (ViT-B/16, identity only, paired + reconstruction batches): runs end to end on all 129,028 training rows, eraser rank equals the number of erased columns, losses finite.
- **Held-out check of the eraser** (`scripts/15_check_erasure.py`, videos disjoint from the eraser's fit data) exposed three things. (1) A first version of the check reported "no effect" because the eraser's fitted flag is not stored in the checkpoint: a script bug, not an engine bug. (2) With all 64 ArcFace-PCA components and only 2,048 fit samples the eraser was noisy (held-out identity R^2 went to -0.10). (3) The grid `scripts/16_erasure_grid.py` (feature extraction on the GPU, probes on the GPU, eraser fits on the CPU) showed why: identity that is linearly readable on held-out videos sits in the **leading components** (held-out identity R^2 before erasure: 0.119 with 8 components, 0.118 with 16, 0.061 with 32, 0.025 with 64) and FF++ train has only about 480 distinct identities, so the effective sample size is the number of identities, not the number of crops. Erasing 8 components removes the readable identity (R^2 0.119 -> -0.001) at a label-AUROC cost of 0.2 points (0.804 -> 0.802); erasing 64 costs 4.2 points and removes nothing more. Shrinkage of the feature covariance (ridge) helps and saturates beyond about 10. **Adopted defaults: `identity_k = 8`, `ridge = 10`, `fit_samples = 4096`.**
- Re-check with the adopted defaults (ViT-B/16, 300 steps, held-out videos): identity cross-covariance 0.0172 -> 0.0072, held-out linear identity R^2 +0.155 -> -0.054, real-vs-fake linear-probe AUROC 0.840 -> 0.832 (a loss of 0.8 points). The nonlinear MLP probe cannot even predict identity before erasure (R^2 -0.71), so nonlinear leakage cannot be assessed with it; claims are restricted to *linear* leakage, as stated in the limitations.
- Tooling added: GPU PyTorch ridge and logistic-regression probes (`src/saneclip/probes.py`, unit-tested against scikit-learn: ridge predictions within 1e-4, logistic decision values correlated above 0.999) for the many probes that E4 will need; the eraser's refit now uses worker processes; the training manifest check, checkpoints and resume are unchanged. 24 tests pass.
- Machine constraint recorded: loading images with worker processes hung once on this 15 GB-RAM machine during a feature-extraction script (it used 16 CPU-seconds in about 2 hours); scripts that only extract features now load in a single process.

Step 9 is therefore **prepared** (tooling complete and verified). It completes only with the final ViT-L/14 runs of the method that the ablation ladder (Step 10) selects.

**Step 10 PILOT DONE (2026-10-08), E3 ablation ladder, ViT-B/16, 12 epochs x 200 steps, seed 0** (`scripts/30_run_ladder.py`, table from `scripts/21_ladder_table.py`; erasure settings identity_k 8, ridge 10; per-variant details in `outputs/E3_pilot/A*/seed0`). Video AUROC:

| Variant | FF++ test | FaceShifter | Celeb-DF | DFDCP | DFDC | Wild | aligned_224 | aligned_512 |
|---|---|---|---|---|---|---|---|---|
| A0 unpaired base | 0.940 | 0.777 | 0.874 | 0.813 | 0.787 | 0.921 | 0.585 | 0.566 |
| A1 + pairing | 0.951 | 0.777 | 0.859 | 0.833 | 0.787 | 0.922 | 0.613 | 0.569 |
| A2 + reconstruction negatives | 0.941 | 0.750 | 0.873 | 0.816 | 0.752 | 0.932 | 0.489 | 0.615 |
| A3 + identity erasure (global) | 0.933 | 0.722 | 0.872 | 0.835 | 0.763 | 0.923 | 0.636 | 0.642 |
| A4 + compression/resolution erasure | 0.931 | 0.728 | 0.865 | 0.797 | 0.736 | 0.906 | 0.553 | 0.620 |
| A5 + class-conditional (full method) | 0.935 | 0.723 | 0.867 | 0.812 | 0.755 | 0.923 | 0.629 | 0.635 |

Pilot reading (single seed, 12 short epochs; **not established until multi-seed**): (1) pairing alone changes nothing consistently (A0 vs A1), as with ViT-L. (2) The only benchmark where the new components help is our own aligned reconstruction set, and mainly the harder 512 px version: +7.3 points for identity erasure (A3) and +6.7 for the full method (A5) over A1. (3) The same components do **not** improve the cross-dataset face-swap sets (Celeb-DF, DFDCP, Wild within about +-1.5 points) and **cost** 2 to 5 points on FaceShifter and DFDC. (4) Adding compression/resolution erasure (A4) did not help beyond identity erasure and was the weakest erasure variant; class-conditional centering (A5 vs A4) recovered most of that (aligned_224 0.553 -> 0.629, DFDC +1.9, DFDCP +1.5). (5) The reconstruction negatives alone (A2) are erratic: aligned_512 up 4.6 points but aligned_224 down 12.4 points (to chance), consistent with an SD-1.5-decoder cue that does not transfer to the SDXL decoder at 224 px unless erasure is added (hypothesis, untested). Sampling error on the aligned sets is about +-1.2 points, but seed-to-seed variation is unknown.

Decision after the pilot: the hypothesis "erasure improves generalization on the hard sets" is **only weakly supported and only on the aligned benchmark**; it is not supported on face-swap cross-dataset sets. Next: measure seed variance (extra seeds of A1, A3, A5) before any claim, and train the two long baselines (ViT-L/14 and ViT-B/16, 90 epochs each, requested to remove the undertrained-baseline objection).

**Next: Phase P3 (E3, ablation ladder), ViT-B/16.** Pilot first with seed 0 on all six variants (A0 unpaired base, A1 +pairing, A2 +reconstruction negatives, A3 +identity erasure, A4 +compression/resolution erasure, A5 +class-conditional) to see whether any component shows a signal before committing to 5 seeds each.

### Step 10 SEED VARIANCE DONE (2026-10-09) - ViT-B/16, 12 epochs, 3 seeds (mean ± std, video AUROC)
| Var | ffpp_test | FaceShifter | Celeb-DF | DFDCP | DFDC | Wild | aligned_224 | aligned_512 |
|---|---|---|---|---|---|---|---|---|
| A1 pairing | .950±.002 | .766±.010 | .871±.008 | .838±.004 | .787±.003 | .931±.008 | .620±.006 | .577±.007 |
| A3 +identity erasure | .931±.002 | .719±.004 | .869±.008 | .814±.020 | .761±.002 | .911±.012 | .593±.034 | .626±.013 |
| A5 full (class-cond.) | .933±.002 | .729±.006 | .866±.004 | .822±.008 | .755±.004 | .909±.011 | .645±.022 | .620±.011 |
(A0 has one seed only: it is not a member of the variance runs.)

Reading: the aligned_512 gain of erasure over A1 is real (+4.3 to +4.9 points, several stds). aligned_224 differences are within noise. On every cross-dataset face-swap set erasure gives no gain and costs 2 to 3 points (FaceShifter -4 to -5, DFDC -3, Wild -2, ffpp_test -2). The seed-0 gain (+7.3) was an overestimate. Claim has to be scoped: erasure helps only on the VAE-reconstruction benchmark and trades accuracy elsewhere. Pairing (A1) is the best cross-dataset variant. Decision: the final comparison reports both A1-style (no erasure) and A5, and the controls (E5) test whether the aligned gain is due to identity concept removal or to any rank-8 projection.

### Step 11a ViT-B/16 90-epoch baseline DONE (2026-10-09) - paired, no erasure, no recon, seed 0
FF++ val 0.983. Video AUROC: ffpp_test .973, FaceShifter .739, Celeb-DF .879, DFDCP .824, DFDC .811, Wild .889, aligned_224 .617, aligned_512 .591.
Reading vs the 12-epoch A1 (3-seed mean): in-domain +2.3, DFDC +2.4, Celeb-DF +0.8, others flat or lower (Wild -4.2, FaceShifter -2.7). Longer training buys FF++ accuracy, not cross-dataset generalisation. Single seed.

### Step 11b ViT-L/14 90-epoch baseline DONE (2026-10-10) - paired, no erasure/recon, seed 0
FF++ val 0.989. Video AUROC: ffpp_test .986, FaceShifter .834, Celeb-DF .946, DFDCP .874, DFDC .888, Wild .934, aligned_224 .760, aligned_512 .635.
vs the 12-epoch L/14 reproduction (E0): ffpp_test +1.2, DFDC +1.8, aligned_512 +5.4, but FaceShifter -2.8, DFDCP -2.7, Celeb-DF +0.7, Wild +0.4. Same pattern as ViT-B: longer training mostly buys in-domain accuracy. Published GenD (video AUROC): Celeb-DF .960, DFDC .871; ours .946 / .888 (their recipe, our crops, single seed).

### Step 12 (E5 controls) DONE for erasure (2026-10-11) - ViT-B/16, 12 epochs, seeds 0-2, video AUROC mean±std
| var | FF++ test | FaceShifter | Celeb-DF | DFDCP | DFDC | Wild | aligned_224 | aligned_512 |
|---|---|---|---|---|---|---|---|---|
| A1 pairing only | .950±.002 | .766±.010 | .871±.008 | .838±.004 | .787±.003 | .931±.008 | .620±.006 | .577±.007 |
| A3 + recon + identity erasure | .931±.002 | .719±.004 | .869±.008 | .814±.020 | .761±.002 | .911±.012 | .593±.034 | .626±.013 |
| A5 full method | .933±.002 | .729±.006 | .866±.004 | .822±.008 | .755±.004 | .909±.011 | .645±.022 | .620±.011 |
| C1 + recon + RANDOM-concept erasure | .938±.006 | .742±.010 | .884±.004 | .803±.013 | .759±.004 | .939±.015 | .585±.077 | .616±.014 |
| C2 + recon + SHUFFLED-identity erasure | .940±.003 | .739±.023 | .875±.003 | .828±.011 | .752±.012 | .925±.013 | .643±.062 | .626±.003 |
| C3 identity erasure, NO recon negatives | .943±.002 | .736±.016 | .863±.003 | .839±.013 | .784±.003 | .906±.007 | .598±.010 | .575±.002 |
(A2 = recon negatives without erasure has seed 0 only so far: aligned_512 .615, DFDC .752.)

FINDING (negative for the original hypothesis): the aligned_512 gain (+4.5 over A1) appears with random-concept and shuffled-identity erasure (C1, C2) just as with real identity erasure (A3, A5), and disappears when reconstruction negatives are removed (C3 = .575 = A1). So the gain comes from the reconstruction negatives, not from erasing identity/nuisance. The "nuisance-erased" component is not supported by this evidence and must not be claimed as the cause. Reconstruction negatives themselves cost DFDC/FaceShifter (-3 to -4 points) and aligned_224 is unstable (std up to .077).

### Step 12b A2 (reconstruction negatives, no erasure) 3 seeds (2026-10-12)
A2: FF++ test .939, FaceShifter .739, Celeb-DF .878, DFDCP .812, DFDC .753, Wild .933, aligned_224 .563±.052, aligned_512 .625±.007.
A2 reaches the same aligned_512 as A3/A5 (.625 vs .626/.620): erasure adds nothing beyond the reconstruction negatives. Reconstruction negatives cost ffpp_test -1.1, FaceShifter -2.7, DFDCP -2.6, DFDC -3.4 vs A1, and make aligned_224 unstable (std .052). DECISION (default, recommended option 1, taken because the user asked to continue): pivot the paper to source-aligned training + reconstruction negatives (A1 vs A2), report nuisance erasure as a controlled negative result.

### Step 13 E4/E6/E7/E8 DONE (2026-10-12) - robustness, calibration, efficiency, identity leakage
Robustness (video AUROC on a fixed 6,000-frame balanced subsample per set, so "clean" differs slightly from the full-set tables; A1/A2 = 3-seed means):
| set / model | clean | jpeg90 | jpeg70 | jpeg50 | resize0.5 | blur1.5 | noise.03 |
|---|---|---|---|---|---|---|---|
| Celeb-DF A1 | .856 | .831 | .797 | .787 | .810 | .790 | .677 |
| Celeb-DF A2 | .867 | .848 | .801 | .809 | .817 | .779 | .695 |
| Celeb-DF B16-90ep | .873 | .869 | .846 | .837 | .826 | .809 | .710 |
| Celeb-DF L14-90ep | .943 | .930 | .934 | .914 | .875 | .857 | .861 |
| DFDC A1 | .755 | .744 | .729 | .717 | .715 | .689 | .694 |
| DFDC A2 | .725 | .713 | .707 | .700 | .695 | .670 | .645 |
| DFDC L14-90ep | .832 | .824 | .813 | .806 | .793 | .776 | .780 |
| Wild A1 | .933 | .931 | .937 | .925 | .893 | .842 | .864 |
| Wild A2 | .933 | .926 | .922 | .911 | .911 | .870 | .877 |
| Wild L14-90ep | .936 | .936 | .929 | .931 | .934 | .928 | .854 |
Reading: reconstruction negatives (A2) do not improve robustness consistently (better blur/noise on Wild, worse everywhere on DFDC). The erasure model A5 is the least robust to JPEG on Wild (.854 at q70 vs .937 for A1). ViT-L/14 is the most robust model, as it is the best clean model. Noise is the weakest perturbation for every model (up to -18 points on Celeb-DF).
Calibration (ECE / Brier on clean frames): all models are poorly calibrated out of domain (ECE .07-.21). A2/A5 have lower ECE on Celeb-DF/Wild (.07-.08 vs .12 for A1), higher on DFDC (.19-.21 vs .175). Operating point fixed at 5% FPR on FF++ val gives out-of-domain FPR 4-23% and TPR 34-81%: a fixed threshold does not transfer.
Efficiency: ViT-B/16 492 img/s, 40k trainable parameters, 0.67 GB peak; ViT-L/14 121 img/s, 103k trainable, 1.7 GB. Reconstruction negatives and the eraser add no inference cost (the eraser is one 512x512 matrix).
Identity leakage (held-out linear ridge R2 of 8 ArcFace PCA components from the features): A1 +.128/+.128, A2 +.114, B16-90ep +.095, C1 (random erasure) +.109, C2 (shuffled) +.113, A3 -.068, A5 -.084. The eraser really removes linearly readable identity (R2 to or below 0) while the controls leave it at .11; yet A3/A5 and C1/C2 reach the same aligned_512. So identity leakage is not what limits performance on this benchmark.

### Step 14 ViT-L/14 90 epochs: A1 (paired) vs A2 (+ reconstruction negatives), seed 0 - DONE (2026-10-13)
Video AUROC [95% CI over videos]:
| model | FF++ test | FaceShifter | Celeb-DF | DFDCP | DFDC | Wild | aligned_224 | aligned_512 |
|---|---|---|---|---|---|---|---|---|
| L14 A1 | .986 | .834 | .946 [.926,.963] | .874 [.846,.902] | .888 [.874,.901] | .934 [.893,.965] | .760 [.749,.773] | .635 [.621,.648] |
| L14 A2 | .985 | .830 | .933 [.910,.953] | .855 [.821,.883] | .874 [.859,.888] | .915 [.866,.954] | .816 [.805,.826] | .728 [.716,.740] |
| delta (points) | -0.0 | -0.4 | -1.4 | -1.9 | -1.4 | -1.9 | +5.6 | +9.3 |
Same trade-off as ViT-B/16, now at 90 epochs and a stronger backbone: reconstruction negatives give +5.6 / +9.3 on the aligned benchmark and cost 1.4 to 1.9 points on every cross-dataset face-swap set (the CIs of Celeb-DF, DFDC and aligned overlap or just separate; single seed, so the face-swap costs are suggestive, the aligned gains are clear). ECE improves on Celeb-DF/Wild (.149 to .080, .145 to .110). Held-out linear identity leakage of A2: R2 +.046. Caveat: the aligned benchmark is built by us with the same VAE family as the training negatives, so the aligned gain measures VAE-reconstruction detection, not general generalisation; the cost on real cross-dataset sets is the honest headline.
Overnight driver (scripts/overnight_driver.ps1) finished the chunks, evaluation and analyses unattended with no freezes after the keep-awake request.

### Step 15 (in progress) Audit: our models on DFD + DF40 (2026-10-13)
ViT-L/14 90 ep, A1 -> A2 (video AUROC), sorted by the set's source-only pixel AUROC (E1):
clean-ish sets (source-only < 0.7): dfdcp -1.9, celebdf -1.4, dfd -0.1, deepfacelab -2.1, dfdc -1.4 (mean -1.4, n=5).
leaky sets (source-only >= 0.7): sadtalker -11.4, whichfaceisreal +16.6, simswap -2.2, wild -1.9, DiT +7.4, heygen -0.5, StyleGANXL +0.6, sd2.1 +0.5, MidJourney -3.1, pixart +1.0, CollabDiff +19.4, styleclip +9.0 (mean +3.0, n=12; Pearson with source-only 0.32).
Reading: reconstruction negatives help on latent-diffusion / VAE-decoded sets (CollabDiff, styleclip, DiT) and hurt on every source-clean face-swap set. Those helped sets are also source-leaky, so the gain cannot be separated from the source confound with the current data (no source-matched version of them). Face-swap/reenactment generalisation is unchanged or worse. External detectors on the same sets and the ranking-change table follow (queue: outputs/queue.txt, log outputs/queue.log).

### Step 15 audit RESULT (2026-10-13): ranking change between source-clean and source-leaky sets (video AUROC, 9 detectors, 17 sets)
clean sets (source-only pixel AUROC < 0.7, n=5): celebdf, dfdcp, dfdc, dfd, df40_deepfacelab. leaky sets (>= 0.7, n=12): wild + 11 DF40 sets.
| model | clean mean (rank) | leaky mean (rank) |
|---|---|---|
| L14 A1 | .926 (1) | .786 (3) |
| L14 A2 recon | .913 (3) | .816 (2) |
| B16 A1 90ep | .862 (5) | .726 (5) |
| Effort | .898 (4) | .816 (1) |
| ForAda | .918 (2) | .709 (6) |
| SBI | .826 (6) | .638 (9) |
| Xception | .763 (7) | .681 (7) |
| UnivFD linear | .752 (8) | .781 (4) |
| UnivFD kNN | .648 (9) | .643 (8) |
Spearman rank correlation clean vs leaky = 0.53. Moves: ForAda 2 -> 6, UnivFD-linear 8 -> 4, Effort 4 -> 1, L14 A2 3 -> 2. Rankings change materially but not totally; the leaky group is dominated by latent-diffusion generators for which the label can also be read off the source. Caveat: the split is by the pixel source-only AUROC threshold 0.7 (a choice to be justified/varied in the paper), single seed for the L14 rows, external detectors on our crops.


### Step 16 E9 + E10 DONE (2026-10-13)
E9 (12 epochs, B-sized, seed 0, video AUROC): DINOv2 ViT-B/14 A1/A2: FF++ test .920/.890, Celeb-DF .711/.700, DFDCP .740/.727, DFDC .716/.700, Wild .803/.797, aligned_512 .555/.581. LAION-2B CLIP ViT-B/16 A1/A2: FF++ test .850/.855, FaceShifter .663/.627, Celeb-DF .664/.704, DFDCP .767/.703, DFDC .669/.657, Wild .796/.851, aligned_512 .564/.592. OpenAI CLIP B/16 (A1, 3 seeds) is far better: Celeb-DF .871, DFDC .787, Wild .931. The effect of reconstruction negatives differs across backbones.
E10: temporal heads on frozen features (trained on FF++ val only) do not beat mean probability consistently (differences within about 2 points, sign changes by set); only B/16 on Wild gains (+3.5, n=174 videos). Decision: keep mean probability as the video score. Files: outputs/E0/*/temporal.json, outputs/E9_backbones/.
Operations note: the queue stalled once when Windows ran out of memory commit (other Java/Gradle processes held about 12 GB); restarted with train.workers=2 in scripts/l14_seed.sh. User paused the PC on 2026-10-13 18:03 and queue resumed 23:27.


### Step 17 ViT-L/14 second seed (2026-10-15) - CORRECTION to Step 14
A1 seed 1 / A2 seed 1 finished (all 21 sets + robustness). A1 is stable across seeds (~1 point). A2 minus A1, seed 0 / seed 1: aligned_224 +5.6/+4.5, aligned_512 +9.3/+9.6, Wild -1.9/-1.6 (consistent); Celeb-DF -1.4/+1.3, DFDCP -1.9/+0.1, DFDC -1.4/+1.6, FaceShifter -0.4/-4.0, FF++ test 0.0/-0.2 (sign flips). The single-seed claim in Step 14 that reconstruction negatives cost 1.4-1.9 points on every face-swap set is NOT supported and has been removed from the draft. Seed 2 (A1, A2) still to run. Lesson repeated: single-seed differences of 1-2 points are noise at this scale.

Step 17 addendum (2026-10-16): DFD/DF40 for seed 1 added. A2-A1 (seed 0 / seed 1): source-clean sets mean -1.4 / +0.3; source-leaky sets +3.0 / +3.9. Consistent gains CollabDiff +19.4/+15.3, WhichFaceIsReal +16.6/+16.6, StyleCLIP +9.0/+8.5, DiT +7.4/+3.6; consistent losses SadTalker -11.4/-6.5, Wild -1.9/-1.6; sign flips SimSwap, MidJourney. Ops: the queue runner has died four times when the Claude app reconnected tools (about 25 GPU hours lost); user declined a scheduled task, so it is restarted by hand (scripts/queue_runner.ps1, resumes from last.pt).

### Step 18 ViT-L/14 three seeds, A1 vs A2 - DONE (2026-10-18)
All 21 sets x 3 seeds x 2 methods (A1: seeds 0,1,2; A2: seeds 0,1,2) evaluated. A2 minus A1 (mean, points): FF++ test -0.1, Celeb-DF +0.2, DFDCP -1.0, DFDC -0.3, DFD -0.5, Wild -2.0, FaceShifter -3.0, DeepFaceLab -1.8, SimSwap +1.3, HeyGen -2.5, SadTalker -7.4, WhichFaceIsReal +18.1, DiT +4.9, StyleGAN-XL +0.8, SD2.1 +0.6, MidJourney +5.0, PixArt +1.0, CollabDiff +20.0, StyleCLIP +8.9, aligned_224 +4.6, aligned_512 +9.3. Source-clean group (<0.7, n=8) mean change by seed: +0.2/+0.9/-0.1; leaky group (n=13): +3.2/+4.0/+5.1. Face-swap/reenactment losses (FaceShifter, DeepFaceLab, Wild, HeyGen, SadTalker) are consistent across seeds; Celeb-DF, DFDCP, DFDC, SimSwap, MidJourney change sign across seeds. Draft Section 6 rewritten with this table. Robustness of A2 seed 2 re-run after a memory-commit hang (Windows pagefile shrank to a 31 GB commit limit).

Step 18 addendum (2026-10-18): ViT-L/14 robustness/calibration over 3 seeds. A2 vs A1: ECE Celeb-DF .076 vs .137, Wild .095 vs .135, DFDC .168 vs .172. At the FF++-val 5% FPR threshold A2 has much higher target FPR (Celeb-DF .23 vs .06, Wild .30 vs .04; TPR .92 vs .79, .89 vs .75). No consistent robustness gain (JPEG/noise within ~1 point; resize/blur small gains on Celeb-DF/Wild). The A2 seed-2 robustness run needed ROBUST_BS=32 ROBUST_WORKERS=2 after a CUBLAS error / MemoryError under memory pressure.

### Step 19 related work (2026-10-18): Section 2 of paper/draft.md written from web searches; paper/references.md lists each reference with verification status (V / partly / U). Novelty caveats: reconstruction negatives = Rajan et al. ICLR 2025 idea applied to faces; shortcut/bias audits already exist for image and audio-visual datasets; GenD already states that pairing avoids shortcut learning. The search was limited (standard web search); repeat before submission.

### Step 20 WP1 counterfactual + WP2 leak probes DONE (2026-10-19) - gate G1 mostly NEGATIVE for the ranking claim
Built per-set matched DF40 variants (scripts/46_make_matched.py): df40p (both classes resampled to the pair's smaller native size) and df40pj (df40p + identical JPEG q75), in addition to df40m (128 px). Evaluated 9 detectors (L14 A1/A2 x3 seeds, B16, Effort, ForAda, SBI, Xception, UnivFD lin/kNN) on all 36 matched sets. Leak probes per feature group (scripts/47_leak_probes.py, outputs/E1_source_only/leak_probes.csv). Analysis: scripts/48_counterfactual.py -> outputs/tables/counterfactual.md.
Findings: (1) matching does NOT remove the leak: source-only AUROC stays 0.68-0.99 on matched DF40 sets (population differences: DF40 reals come from other datasets). The 128 px variant removes most of the frequency leak on HeyGen/StyleCLIP only. (2) Detector AUROC is fragile: mean absolute change 4.5-9.6 points per detector (pair-min+JPEG vs original), single-set swings up to -35 (UnivFD MidJourney), -25 (SBI StyleCLIP), -23 (A2 CollabDiff). (3) Rankings are stable: Kendall tau original vs matched 0.94-1.00 (CI lower bounds 0.61-0.89). (4) Reconstruction-negative gain shrinks but survives on CollabDiff (+20.0 -> +6.8 to +12.4, 3/3 seeds), StyleCLIP (+8.9 -> +3.7 to +9.2), WhichFaceIsReal (+18.1 -> +8.4 to +18.1).
Non-DF40 leak probes: Celeb-DF 0.48, DFDCP 0.50, DFD 0.55, FF++ test 0.54 (clean); DFDC 0.64; FaceShifter 0.67; WildDeepfake 0.88 (colour 0.84, border-only 0.79).
Consequence: the claim "source leakage changes detector rankings" is not supported; "absolute DF40/Wild scores are unreliable and partly measure set construction, relative order is robust" is. Per Q1_PLAN gate G1 this weakens the audit headline; decision with supervisor. Continue WP3 (mechanism), WP4, WP6, WP7.

### Step 21 WP4 leak dependence DONE (2026-10-19) - scripts/49_leak_dependence.py -> outputs/tables/leak_dependence.md
17 original sets, 9 detectors, leak = all-feature source-only AUROC (0.48-1.00). Two-way fixed effects (detector + set effects + detector x leak), relative to L14 A1, AUROC points per +0.1 leak, bootstrap over sets: UnivFD linear +4.27 [+3.11, +6.52], UnivFD kNN +2.52 [+0.04, +4.62], L14 A2 recon +1.48 [+0.42, +3.22], Forensics Adapter -2.28 [-3.47, -1.13]; others' CIs include 0. Detectors differ in how much they profit from the source shortcut: frozen-feature probes and the reconstruction-trained model profit most, Forensics Adapter least. Within-family rank agreement (cleaner vs leakier half): face-swap 0.85, synthesis 0.63. Raw per-detector slopes are mostly negative with wide CIs (leaky DF40 synthesis sets are also harder), which is why the fixed-effects version is the one to report.

### Step 22 WP6 release tool + WP7 draft v2 + WP8 references (2026-10-19)
tools/source_control.py (probe / match) tested end to end; docs/RELEASE.md lists artifacts and a reporting template. paper/draft_v2.md restructured around the audit + counterfactual + controls (v1 kept). All references now verified (paper/references.md). NEW OVERLAP: Dual Data Alignment (Chen et al., NeurIPS 2025) already reports that VAE reconstructions are frequency-misaligned with real images and aligns them, so our mechanism finding and the A2f variant are confirmations on faces, not new methods. Stay-Positive is by the Aligned Datasets authors (Sundara Rajan and Lee, ICML 2025).

### Step 23 WP5 coverage (2026-10-19)
User approved downloading DeepfakeBench checkpoints and checking Deepfake-Eval-2024. Downloaded 12 FF++-trained DeepfakeBench v1.0.1 detectors (UCF, SRM, SPSL, F3Net, CORE, RECCE, EfficientNet-B4, Capsule, FFD, CNN-Aug, Meso4, Meso4-Inception; 1.2 GB, sizes verified; licence CC BY-NC 4.0) to external/weights/deepfakebench/. scripts/50_deepfakebench_eval.py builds each with the unmodified DeepfakeBench class and config (stubs only for the package __init__, tensorboard and kornia; placeholder ImageNet state overwritten by the checkpoint; weights_only loading); all 12 load with 0 missing parameters. Queued on all 57 sets after the A2F runs. Check their FF++ test AUROC before using them (our crops differ from DeepfakeBench's).
Deepfake-Eval-2024: Hugging Face, gated (log in and accept conditions), licence CC BY-SA 4.0, evaluation-only (training forbidden), 20.3 GB. Not downloaded: the user must accept the conditions themselves.

### Step 24 DeepSpeak v2 test subset (2026-10-25)
Access approved on Hugging Face (faridlab/deepspeak_v2, gated, free for academic institutions; evaluation only in our use). 25 zips (134 GB) were NOT downloaded: scripts/51_deepspeak_extract.py reads selected members by HTTP range requests, crops faces (insightface, CPU, same align_crop as all sets), deletes each video. Selection: official test identities (56 of 280), 100 fakes per generator (diff2lip, facefusion, hellomeme, latentsync, liveportrait, memo) + 600 reals. Result: 1,200 videos, 9,576 crops (real 4,780, fake 4,796) -> data/manifests/eval_deepspeak.csv.
Leak probe (scripts/47_leak_probes.py): all-feature source-only AUROC 0.88 (border-only 0.80, frequency 0.79, sharpness 0.71, colour 0.63, compression 0.58). Per generator vs real: facefusion 0.66, diff2lip 0.75, hellomeme 0.82, liveportrait 0.83, latentsync 0.86, memo 0.87. CORRECTION of my earlier statement: DeepSpeak is NOT clean even though fakes are generated from the same people and recordings; native sizes differ (real 640x480 and 1280x720; hellomeme/memo 512x512 fakes). It is much less leaky than the DF40 synthesis sets (0.95-1.00), which makes it a useful intermediate point on the leak axis.

### Step 25 twelve more DF40 methods queued (2026-10-25)
User downloaded 12 more DF40 test methods (SiT, StyleGAN3, e4e, BlendFace, FaceDancer, FSGAN, InSwapper, UniFace, FOMM, LIA, TPSM, Wav2Lip) into Datasets/DF40/DF40 test/. scripts/03_ingest_precropped.py extended (DF40 table + --methods filter + merge of df40_selected.csv / unreadable list); 06_build_manifest.py DF40_METHODS extended; 46_make_matched.py --methods filter. All new methods use the Celeb-DF ('cdf') domain only, like the first 12 (the 'ff' FF++-domain folders are not used: FF++ is our training domain). e4e fakes = GAN inversions in <Celeb|YouTube>-real/inversions. Queue chain (after the DeepSpeak evaluations): ingest -> manifests (phash leakage check runs; inspect data/manifests/manifests_report.json) -> matched variants df40p/df40pj -> leak probes (48 set variants) -> 33 detectors on all 48. Expected about 12 GPU hours. DF40 coverage then 24 of 40 methods.

### Step 26 FINAL AUDIT over 24 detectors x 30 sets (2026-10-26) - scripts/52_full_audit.py -> outputs/tables/full_audit.md, full_audit_auroc.csv
All 122 queued jobs finished 2026-10-25 21:55. 24 detectors (ours: L14 A1/A2 x3 seeds, B16 A1 90 ep, B16 A1/A2/A2f 12 ep x3 seeds; Effort, ForAda, SBI, Xception, UnivFD lin/kNN; 12 DeepfakeBench), 30 original sets (Celeb-DF, DFDCP, DFDC, DFD, Wild, DeepSpeak, 24 DF40 methods), each with 3 matched variants for DF40.
KEY RESULTS (several revise the earlier 9-detector / 17-set statements):
1. Rank agreement clean vs leaky sets is HIGH over all 24 detectors: Spearman 0.83 [0.74, 0.89] at cut 0.7 (0.84-0.91 at other cuts). The earlier 0.55 [0.28, 0.77] came from only 9 detectors. The coarse order (CLIP-based > CNN-based) is stable.
2. Among the 9 strongest detectors (mean AUROC >= 0.74; includes several of our own training variants) agreement is LOW: 0.27 [0.03, 0.63] at 0.7, 0.40 [0.15, 0.67] at 0.85. Fine ranking of top detectors depends on the set type. Caveat: near-identical own variants make this noise-sensitive.
3. Counterfactual over 24 DF40 methods, 21 detectors: Kendall tau vs original 0.86 (128 px), 0.97 (pair-min), 0.88 (pair-min + JPEG); mean absolute AUROC change per detector 2.3 / 0.5 / 4.0 points (lower than the earlier 12-method figures).
4. Leak dependence (two-way FE, vs L14 A1; points per +0.1 leak): UnivFD linear +3.48 [2.29, 5.41], UnivFD kNN +2.21 [0.59, 3.72], L14 A2 +1.42 [0.49, 2.96], Forensics Adapter -2.75 [-4.24, -1.41]; all other 18 detectors' CIs include 0.
5. Within-family rank agreement (cleaner vs leakier half): face-swap 0.82 (11 sets), synthesis 0.66 (8), reenactment 0.31 (6).
6. Reconstruction negatives, L14 A2 minus A1 over 30 sets: synthesis +4.5 (mean, n=8), editing +10.3 (3), face-swap -0.7 (11), reenactment -1.3 (6; median -3.5), WildDeepfake -2.0, DeepSpeak -1.7; clean sets (<0.7, n=6) -0.7; leaky (>=0.7, n=24) +2.2; negative on 43% of sets, 65% of swap+reenact sets. New large effects: TPSM +12.8, Wav2Lip -7.7, InSwapper -7.2, FOMM -4.5. A2f (frequency-matched) changes where gains land (HeyGen +10.3, StyleGAN-XL +11.6) but keeps most of the CollabDiff/StyleCLIP gain.
DeepSpeak: leak 0.88 (not clean), L14 A2-A1 = -1.7.

### Step 27 Goal 2/3 experiments (2026-10-26)
(a) scripts/54_match_deepspeak.py: per-generator DeepSpeak sets, reals restricted to 640x480 recordings, raw vs matched (common effective side 192 px + JPEG q75). RESULT: matching does NOT make DeepSpeak clean. All-feature leak raw -> matched: Diff2Lip 0.82 -> 0.74, FaceFusion 0.75 -> 0.72, HelloMeme 0.91 -> 0.90, LatentSync 0.91 -> 0.82, LivePortrait 0.90 -> 0.87, MEMO 0.92 -> 0.85; border-only still 0.59-0.86 although fakes are generated from the same people and recordings: generators re-render the whole frame with their own look. So no clean modern multi-generator reference set exists in our data; the clean reference sets remain Celeb-DF 0.48, DFDCP 0.50, DFD 0.55, DFDC 0.64 (older face-swap generators).
(b) scripts/55_inject_leak.py (causal test): on Celeb-DF, DFDCP, DFD, DFDC (clean, base probe 0.49-0.59) a fixed video-level subsample (300+300 videos, up to 8 frames) is evaluated as base / real_down / fake_down / real_jpeg / fake_jpeg (only one class degraded: 112 px or JPEG q40). Probe on injected sets 0.996-1.0. All 33 detectors queued on these 20 sets + the 12 DeepSpeak sets (outputs/queue.txt). Analysis to write: per detector, AUROC change when only reals or only fakes are degraded.

### Step 28 head-to-head flips (2026-10-26) - scripts/56_head_to_head.py -> outputs/tables/head_to_head.md
9 detectors (L14 A1/A2, Effort, ForAda, UnivFD linear, SBI, B16 A1 90ep, DFB SRM/UCF), 36 pairs, 6 clean (<0.7) vs 24 leaky sets. 12 pairs flip sign, 21 have clean-minus-leaky intervals excluding 0, 10 both. Examples: ForAda - UnivFD linear +15.6 (6/6 wins) clean vs -3.6 leaky, dd +19.2 [14.5, 23.8]; Effort - ForAda -1.6 vs +8.4, dd -10.1 [-14.0, -6.4]; L14 A1 - A2 +0.7 vs -2.2, dd +2.8 [0.2, 5.7]. Within the face-swap family only (7 clean, 4 leaky at cut 0.75): Effort-ForAda -1.4 vs +7.9, L14 A2-ForAda -1.0 vs +9.7, L14 A1-A2 +1.6 vs -0.8 remain significant, so family is not the only driver. Caveat: the clean group is 6 older face-swap sets. Added as Section 5.5 of paper/draft_v3.md.

### Step 29 injection test over 24 detectors DONE (2026-11-09) - scripts/55_inject_leak.py, 57_injection_analysis.py -> outputs/tables/injection.md, injection_auroc.csv
Clean sets Celeb-DF, DFDCP, DFD, DFDC, fixed subsample (300+300 videos, <=8 frames), only one class degraded (112 px or JPEG q40). Probe on injected sets 0.996-1.0. 17 of 24 detectors respond by >= 5 AUROC points to at least one intervention; JPEG response negative (compression read as REAL) for 16 detectors (Effort -4.1, ForAda -5.1, SBI -5.7, Xception -19.2, UnivFD linear -30.6, DFB recce -24.4, srm -17.8, ...), positive (read as FAKE) for our six CLIP LayerNorm models (+2.8 to +8.5); resolution response small (mean |2.8| for detectors with base AUROC >= .74; UnivFD linear +13.0 the exception). Added as Section 5.6 of paper/draft_v3.md (abstract, contributions, conclusion updated). Queue notes: runner now retries failed jobs with fewer loader workers; D: free space recovered to 71.7 GB. DeepSpeak matched sets (dsraw_/dsm_) are evaluated for all detectors (outputs/E0/*/eval/dsm_*.json); not yet written up.

### Step 30 data-leakage audit (2026-11-17) - docs/DATA_LEAKAGE_AUDIT.md (+ .pdf)
Classic train/test leakage: none found, except FF++ identity overlap between splits (14.9% of val and 13.7% of test real videos have an ArcFace match >= 0.45 in train; removing them changes FF++ test AUROC by -0.14 to -0.25 points) and non-independence of the 30 test sets (18 of 24 DF40 sets share the same 2,000 Celeb-DF real crops). External test sets contain no FF++ training identities (0% for Celeb-DF, DFDCP, DFDC, DFD, Wild, DeepSpeak). Source leakage root causes: size/format mismatch (metadata-only AUROC 1.00 in 7 sets), generator/real-source difference (leak 0.54 paired originals, 0.84 re-rendered, 0.95 generated from scratch), shared reals, resampling that turns size gaps into sharpness cues (matching lowers mean leak only 0.887 -> 0.851; 11 of 24 stay >= 0.85), compression shortcut (17 of 24 detectors respond >= 5 points). New scripts: 59_identity_overlap.py, 60_ffpp_identity_effect.py.

## Step 31 - Cluster bootstrap (2026-11-23)
scripts/62_cluster_bootstrap.py, 11 real-source clusters. Rank agreement all 24: 0.83 [0.40, 0.87]; 9 strongest 0.27 [-0.18, 0.57]; leak dependence 7 of 23 detectors exclude 0; head-to-head 12 flip, 17 significant, 9 both. Output outputs/tables/cluster_bootstrap.md.

## Step 32 - Leak-matched evaluation (2026-11-23)
scripts/61_leak_matched_eval.py. 26 of 30 sets matchable; mean leak 0.825 -> 0.553 (border 0.74 -> 0.545); 21 sets leak-controlled (<=0.65 both). Detector AUROC changes <=1.6 points; rank agreement clean vs leaky 0.94 unmatched / 0.93 matched; headline pair differences unchanged. Output outputs/tables/matched_eval_*.csv. Paper: paper/draft_v4.md Section 5.7.

## Step 33 - Celeb-DF++ (2026-12-02)
Raw DF40 (63 GB) deleted with user permission after verifying all 87,783 processed crops exist. Celeb-DF++ in Datasets/Celeb-DF-v3; scripts/63_celebdfpp_list.py (840 fake + 178 real test videos), 02_extract_faces.py --frames 8 -> data/processed/celebdfpp (7,419 crops), 21 per-method sets + combined. 33 jobs scored (24 detectors). Leak: 9 clean (all 7 face-swap, AniTalker, LivePortrait), 12 leaky 0.74-0.95. Clean vs leaky rank agreement 0.18 (22 det), 0.47 (9 strongest); SBI-SRM +7.7 vs -21.2. Paper Section 5.8; scripts/64_celebdfpp_analysis.py.
