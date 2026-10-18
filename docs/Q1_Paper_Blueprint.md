# SANE-CLIP Blueprint (standalone, from scratch)

**Source-Aligned, Nuisance-Erased CLIP for Generalizable Deepfake Detection**

Status: research proposal. Nothing here is a tested result and no improvement over published methods is guaranteed. Numbers quoted from other papers were read from their abstracts/tables on 2026-10-05; re-verify before citing. Novelty must be re-checked by a fresh literature search in week 1 and again before submission.

---

## 1. Goal and positioning

**Goal:** a Q1-journal-grade paper on zero-shot cross-dataset and cross-generator face-forgery detection, trained on FaceForensics++ only.

**Core idea:** detectors leak *nuisance variables* (identity, compression level, resolution, source dataset). Remove them with (a) source-aligned training data and (b) a closed-form linear erasure layer on a parameter-efficient CLIP detector, then prove the mechanism with held-out probes and controls.

**Claims (keep narrow, each testable):**
1. Cross-dataset detectors encode nuisance variables, measurable by held-out probes.
2. Closed-form linear erasure reduces them; random-concept and shuffled-label erasure do not help.
3. Source-aligned data + erasure improve zero-shot AUROC on the *hard* benchmarks (DF40 Protocol-3, Celeb-DF++, DeepSpeak v2, aligned diffusion test).
4. We release a source-matched diffusion-face benchmark and the full evaluation toolkit.

**Fallback paper (if claim 3 fails):** diagnostic + benchmark paper (claims 1, 4 plus an honest negative result).

**Related work to cite and beat/compare:**
- GenD, WACV 2026 (arXiv 2508.06248): LayerNorm-only tuning of CLIP/PE/DINOv3, L2-norm + alignment/uniformity; reports CLIP ViT-L/14 at 96.0 AUROC on Celeb-DF v2, 14-dataset mean 91.2; paired same-source data +4.7 mean AUROC.
- "Unlocking the Hidden Potential of CLIP" (arXiv 2503.19683), Effort (ICML 2025, arXiv 2411.15633), Forensics Adapter (CVPR 2025), UnivFD (CVPR 2023, arXiv 2302.10174), DiffusionFake (arXiv 2410.04372).
- Implicit Identity Leakage (CVPR 2023): closest prior work on identity leakage (architectural remedy).
- Aligned Datasets (ICLR 2025, arXiv 2410.11835): autoencoder-reconstruction negatives.
- LEACE (NeurIPS 2023, arXiv 2306.03819; code github.com/EleutherAI/concept-erasure).
- Benchmarks: DF40 (NeurIPS 2024, arXiv 2406.13495), DeepfakeBench (arXiv 2307.01426, github.com/SCLBD/DeepfakeBench), Celeb-DF++ (arXiv 2507.18015), DiFF (arXiv 2401.15859), DeepSpeak (arXiv 2408.05366), Deepfake-Eval-2024 (arXiv 2503.02857).

---

## 2. Design principles (why the plan looks like this)

| Principle | Reason |
|---|---|
| Start from the strongest known cheap recipe (LayerNorm-tuned CLIP + L2-norm) | Published CLIP baselines are already strong; a weaker base makes every later claim meaningless |
| Remove shortcuts in the *data* first, then erase in the *features* | Erasure is a second line of defence, not a patch for bad data |
| Every benchmark gets a source-only control | DF40 itself warns that a real/fake resolution gap can invert AUC |
| AUROC/EER/TPR@FPR, never accuracy as headline | Class ratios differ across datasets; accuracy at 0.5 can collapse to "all fake" |
| Thresholds fixed on source validation only | Tuning on a target set breaks the zero-shot claim |
| Multiple seeds, video-level resampling | Frames from one video are correlated; single runs cannot support small gains |
| Re-run baselines on identical preprocessing | Copying numbers across different protocols is not a fair comparison |

---

## 3. Architecture

```
face crop 224x224 (aligned, lossless)
   -> CLIP ViT-L/14 image encoder (only LayerNorm params trainable, ~0.03%)
   -> CLS token -> L2-normalise  z
   -> Linear nuisance eraser  E(z) = z - (z - mu) A      [A, mu: closed-form LEACE, refit each epoch, no gradient]
   -> Linear head (-> 1 logit)
   loss = BCE + alpha * Alignment(z) + beta * Uniformity(z)       (alpha=0.1, beta=0.5, GenD values for ViT-L/14)
```

Training-only inputs (not needed at inference): nuisance vector per sample Z = [JPEG quality, resize factor, dataset-of-origin one-hot, ArcFace-PCA identity vector].

| Component | Why |
|---|---|
| LayerNorm-only tuning | Reported to beat LoRA/BitFit/full fine-tuning in this literature; ~0.03% parameters; fits an 8 GB GPU |
| L2 normalisation + alignment/uniformity | Hypersphere geometry; L2-norm was the most impactful single regulariser in the CLIP-deepfake ablations |
| Same-source real/fake pairs in each batch | Removes unrelated-video shortcuts (GenD: +4.7 mean AUROC) |
| Reconstruction negatives (real -> SD-VAE encode/decode, no denoising, labelled fake) | Real and fake share content, size and format, so only the decoder fingerprint remains; gives diffusion sensitivity without training on generated faces |
| LEACE erasure | Closed form, provable *linear* guarantee, no adversarial instability, cheap to refit |
| Identity from ArcFace embeddings of the pixels shown | A face-swap fake carries the swapped-in identity; video IDs are only a proxy |
| Compression/resolution as nuisances | Their values are logged by the augmentation, so labels are free |

**Design choices to ablate, not assume:** global vs class-conditional erasure (centre within real/fake so the label signal is kept); which nuisances to include; continuous ArcFace-PCA (64-d) vs discrete identity clusters; erasure in the training loop vs head-only.

**Honest limit:** erasure is linear. Report MLP probes too; expect residual nonlinear leakage.

---

## 4. Datasets

### Training
| Dataset | Use | Why |
|---|---|---|
| FaceForensics++ c23, official 720/140/140 video split (Deepfakes, Face2Face, FaceSwap, NeuralTextures; FaceShifter optional) | Train/val | Community standard; makes results comparable with GenD/Effort/ForAda |
| FF++ original (real) frames | Real class + reconstruction source | Same-source pairing |
| FFHQ (a train subset, disjoint from every eval image) | Extra real source for reconstruction negatives | High-quality faces from a different capture pipeline |

### Zero-shot cross-dataset evaluation (train on FF++ only)
Celeb-DF v2 (official test list), DFDC, DFDCP, Google DFD, FFIW, WildDeepfake, DeepSpeak v1.1 and v2, Celeb-DF++, KoDF (optional).
*Why:* matches GenD's 14-dataset protocol and adds the newest sets where headroom remains.

### DF40 (via the DeepfakeBench interface; controlled access, request in week 1)
- Protocol-1 (cross-forgery, same domain): sanity check.
- Protocol-2 (same forgery, FF++ domain -> Celeb-DF domain): isolates domain shift.
- **Protocol-3 (unseen forgery + unseen domain): headline.** Include FS (SimSwap, BlendFace, e4s, FaceDancer, DeepFaceLab), FR (SadTalker, Wav2Lip, HeyGen), EFS-diffusion (SD-2.1, DDPM, RDDM, PixArt-alpha, DiT-XL/2, SiT-XL/2, MidJourney, WhichFaceIsReal), EFS-GAN (StyleGAN2/3/XL, VQGAN), FE (CollabDiff, StyleCLIP).
- Protocol-4 (one-vs-all): optional, report on a subset.
- DF40 real data come from FF++ c23 and Celeb-DF (plus CelebA/FFHQ/VFHQ for some test-only methods). Report an original and a resolution-matched variant.

### Diffusion / in-the-wild
- **Aligned reconstruction benchmark (ours):** held-out FFHQ/CelebA-HQ reals plus their reconstructions through a *different* VAE than training (e.g. train SD-1.5 VAE, test SDXL VAE).
- DiFF (T2I/I2I/FS/FE, 500k+ images), Deepfake-Eval-2024 image subset (small real-world check).

Licences: FF++, Celeb-DF, DFDC, DeepSpeak, DF40 need agreements; record them in the data statement.

---

## 5. Preprocessing (identical for every dataset, train and test)

1. 32 uniformly spaced frames per video.
2. Largest face, RetinaFace/insightface detection, 5-point alignment, 1.3x margin, 224x224, saved as lossless PNG. *(Matches DeepfakeBench/GenD so baselines are comparable.)*
3. Rejection-only quality filter (face < 80 px, very low sharpness). **No quality-based frame selection.** *(Selection reintroduces the shortcuts being studied.)*
4. CLIP mean/std normalisation.
5. One manifest row per crop: path, dataset, split, label, video_id, source_video_id, method, category, frame_idx, orig_w, orig_h, compression (+ identity_id, phash optional).
6. **Leakage checks:** official split files; video-level and source-level split integrity; no identity in two splits where metadata exists; perceptual-hash near-duplicate check across splits and datasets. The pipeline must refuse to train if any check fails.
7. Train-time augmentation with logged parameters: flip, small affine, colour jitter, blur, down-up resize, JPEG (quality 40-100). Logged values become nuisance labels.
8. For any source-matched test: apply identical random resize + JPEG to real and fake.

---

## 6. Training protocol

- GenD recipe: Adam (0.9, 0.999), no weight decay; LR warm-up 1e-5 -> 3e-4 over 1 epoch then cosine to 1e-5; about 20 epochs; effective batch 128; loss weights alpha 0.1, beta 0.5.
- Batches: >= 50% same-source real/fake pairs, a fraction of the fakes replaced by reconstruction negatives, rest class-balanced random.
- Erasure: refit each epoch from a frozen forward pass over a training subset (about 4k samples) under training augmentation.
- Model selection on FF++ validation only; operating threshold (e.g. 5% FPR) fixed on FF++ validation only.
- **RTX 4060 8 GB plan:** bf16, gradient checkpointing, micro-batch 8-16 with gradient accumulation. Measure img/s on day 1. Use ViT-B/16 for ablations (5 seeds) and ViT-L/14 for final results (3 seeds); rent a cloud GPU for final ViT-L runs if throughput is too low.

---

## 7. Baselines (re-run on identical splits, preprocessing and seeds)

1. UnivFD-style CLIP linear probe / kNN.
2. GenD / LNCLIP recipe (our base and main competitor).
3. Effort (official code).
4. Forensics Adapter (official code/weights if released).
5. SBI (official landmark-based) and a DeepfakeBench Xception reference.
6. GRL adversary using ArcFace identity (does erasure beat the adversary?).

---

## 8. Experiments (each with a decision gate)

| ID | Experiment | Why | Gate |
|---|---|---|---|
| E0 | Reproduce GenD/Effort/UnivFD on our data | Credibility | Within ~2 AUROC of published, else fix pipeline |
| E1 | Source-only control on every benchmark | Detect leaky benchmarks | Report or fix leaky ones |
| E2 | Main comparison (all cross-dataset sets, DF40 P2/P3) | Headline | Must win or tie on hard sets |
| E3 | Ablation ladder: base -> +pairing -> +recon negatives -> +identity erasure -> +compression/resolution erasure -> +class-conditional | What each part contributes | Remove any step without a consistent gain |
| E4 | Mechanism: linear + MLP probes for identity, compression, resolution, source; ArcFace retrieval mAP; before vs after erasure; relate probe drop to AUROC gain across seeds/variants | Causal evidence | If probes drop but AUROC does not improve, report that |
| E5 | Controls: random-concept erasure, shuffled-identity erasure, erasure-only, alignment-only | Rule out generic regularisation | Controls must be worse than true erasure |
| E6 | Robustness: JPEG sweep, blur, resize, noise, H.264 c23/c40 | Real-world behaviour | Report degradation curves |
| E7 | Operating point: ECE, EER, TPR@1%/5% FPR, source-val threshold | Honest deployment numbers | No target tuning |
| E8 | Efficiency: trainable params, latency, memory | Practicality | - |
| E9 | Subgroup analysis (where labels exist) | Demographic bias is a known limitation in this literature | Optional |
| E10 | Grad-CAM/attention and failure cases | Interpretability | Keep short |

**Metrics:** video-level AUROC (primary), frame-level AUROC, EER, TPR@1%/5% FPR, AP. Confusion matrices only in an appendix at the source-validation threshold. Always report class balance.
**Statistics:** 5 seeds (ViT-B) / 3 seeds (ViT-L), mean +/- std; bootstrap 95% CIs resampling *videos*; paired bootstrap or DeLong tests against the strongest baseline; Holm correction across datasets.

---

## 9. Source-confound controls

- **Source-only classifier:** gradient-boosted model on trivial features (original size, colour statistics, high-frequency energy, 8-px block strength) with video-grouped cross-validation. AUROC near 0.5 = clean benchmark; above about 0.7 = leaky.
- **Matched pipeline:** reals and fakes decoded, cropped, resized and recompressed identically.
- **Resolution-matched DF40 variant.**
- **Aligned reconstruction test.**
- Report every headline number on both original and matched variants.

---

## 10. Project layout

```
SANE-CLIP/
  configs/base.yaml          # all hyper-parameters; experiments are overrides
  docs/                      # this blueprint
  src/saneclip/              # erasure, models, losses, metrics, probes, engine, data/{manifest,sampler,dataset}
  scripts/                   # train, evaluate (written); extract_faces, make_recon_negatives, compute_identity,
                             #   source_only_control, build_manifest, benchmark_throughput (still to write)
  tests/                     # erasure maths, metrics, manifest/leakage, sampler, CPU end-to-end smoke
  data/ outputs/             # git-ignored
```
Built and passing so far: erasure, losses, models, metrics, probes, manifest/leakage checks, paired sampler, dataset, training/eval engine, train/evaluate CLIs, config, 12 tests including an end-to-end CPU smoke test on synthetic data. Not yet written: the data-preparation scripts. Nothing has been run on real data or with real CLIP weights.

---

## 11. Timeline (about 18 weeks, one GPU)

| Weeks | Work |
|---|---|
| 1-2 | Environment, throughput benchmark, DF40/dataset access requests, fresh novelty search |
| 2-4 | Face extraction, manifests, leakage checks, ArcFace cache, aligned benchmark |
| 4-6 | E0 baseline reproduction, E1 source-only controls |
| 6-12 | Run SANE-CLIP, E2-E3 on ViT-B with 5 seeds |
| 12-15 | E4-E7 mechanism, controls, robustness; ViT-L final runs (3 seeds) |
| 15-18 | One script generates every table/figure from raw predictions; writing; internal review; release |

Decision points: end of week 6 (can we reproduce the baselines?), end of week 12 (do we win on the hard sets?).

---

## 12. Writing, ethics, venue

**Structure:** Introduction (nuisance-leakage problem) -> Related work (50+ references incl. 2024-2026) -> Method -> Protocol (data, preprocessing, leakage checks) -> Results (main, ablation, mechanism, controls, robustness) -> Discussion and limitations (linear-only erasure, face-detector dependence, demographic bias, no temporal model, no adversarial attacks) -> Ethics and data statement -> Reproducibility.
**Release:** code, configs, split files, aligned benchmark, evaluation scripts, seeds.
**Venue:** IEEE TIFS fits the scope and is Q1 but very competitive; realistic only if the hard-set wins hold over 3+ seeds. Otherwise a strong Q1 applied journal in pattern recognition/AI. Check current SJR quartile per journal. A workshop submission of E0-E2 is a cheap way to get reviewer feedback.

---

## 13. Risks and outcomes

| Risk | Response |
|---|---|
| The plain GenD recipe already matches us; erasure adds nothing | Publish the diagnostic + benchmark paper |
| Probes drop but AUROC does not improve | Report it; conclude nuisance leakage is not the bottleneck |
| Compute too low for multi-seed ViT-L | ViT-B for ablations, rented GPU for final runs |
| DF40 access delayed | DiFF + aligned benchmark as backup |
| Reviewers see the method as incremental over LEACE/GenD | Lead with rigorous protocol, nuisance set, controls and the released benchmark |
| Prior work already combined these ideas | Repeat the literature search in week 1 and before submission |

Every outcome above produces a publishable, honest paper. No outcome guarantees a win over published methods.
