# Project guide: "Low-Level Separability in Face-Deepfake Test Sets"

A plain-language explanation of the whole project: what we wanted, what we did, how, with which data, tools and detectors, what came out, and what the paper claims. All numbers are the ones in `paper/draft_v5.html` (built by `scripts/102_make_draft_v5.py`).

---

## 1. The problem we started from

Deepfake detectors are trained on one dataset, usually FaceForensics++ (FF++). They are then compared by their AUROC on other "unseen" test sets: Celeb-DF, DFDC, DF40 and others. AUROC runs from 0.5 (guessing) to 1.0 (perfect).

That comparison is fair only if the real and fake videos in a test set differ **only in the manipulation**. In practice many test sets are assembled from different sources:
- real videos come from one collection, stored at one resolution, codec and bitrate;
- fakes come from a generator that saves another format or size.

A classifier can then tell real from fake from **simple image statistics**, such as sharpness, colour, compression or file size, without looking at the deepfake at all. We call this **low-level separability**. Where we can show that it comes from how the set was built, we call it **construction leakage**.

## 2. What we wanted (research questions)

1. **How much?** How separable are real and fake in each test set from simple statistics alone?
2. **From where?** Does that separability come from how the set was stored (construction) or from the generator itself?
3. **Does it matter?** Do detectors react to such low-level differences?
4. **Does it change the verdict?** If we remove those differences, do detector scores and rankings change?
5. **Training ideas.** Do two popular training components (erasing nuisance features, adding reconstruction negatives) really help, or only look like they help?

## 3. How the project unfolded (history)

1. **Our own detector.** We first built and trained a CLIP-based detector ("SANE-CLIP", following the GenD recipe) and wrote a draft paper (v4) about "source leakage in 30 test sets".
2. **Audit.** We then audited draft v4 in eight phases (`paper/AUDIT_draft_v4.md`):

   | Phase | What it did | Output file |
   |---|---|---|
   | 1 | Re-checked every number and the statistics; replaced weak tests with identity-grouped probes, BCa bootstrap intervals and Holm correction | `PHASE1_RESULTS.md` |
   | 2 | Built a provenance table (where every real and fake comes from, size, format) | `PHASE2_RESULTS.md` |
   | 3 | Re-ran external detectors with their official preprocessing | `PHASE3_RESULTS.md` |
   | 4 | Ran six new experiments, E1–E6 | `PHASE4_RESULTS.md` |
   | 5 | Decided what the claims may say (the "separability" framing; continuous analysis) | `PHASE5_RESULTS.md` |
   | 6 | Checked related work and references | `PHASE6_RESULTS.md` |
   | 7 | Reproducibility: checkpoint hashes, software versions, settings | `PHASE7_RESULTS.md` |
   | 8 | Rewrote the paper as draft v5 | `PHASE8_NOTES.md` |

3. **Re-check.** We re-checked Phases 1–4 (`RECHECK_PHASE1_4.md`) and fixed four reporting errors.
4. **Pre-submission work.** Draft v5 got figures, a LaTeX version, dataset licence checks (`DATASET_TERMS.md`), verified references, an ethics statement and the author list.

The audit changed the paper's message. v4 said "test sets leak and inflate scores". The evidence supports a more careful message, given in Section 9 below.

## 4. Datasets: how many and for what

There are **10 datasets** in total.

- **Test sets:** 30 test sets, plus the 21 generator sets of Celeb-DF++.
- **Training:** FF++ only.
- **Reconstruction tests:** FFHQ.

| Dataset | Role | Size used |
|---|---|---|
| **FaceForensics++ (FF++) c23** | **Training** of every detector (ours and external); in-domain test; FaceShifter as in-domain reference | 129,028 training and 21,057 validation crops |
| **Celeb-DF v2** | Test | 515 test videos |
| **DFDC** | Test (drawn from DFDC *training* parts 00–04, never seen by the detectors) | 2,238 videos |
| **DFDCP** (DFDC preview) | Test | 654 videos |
| **DFD** (Google/Jigsaw) | Test | 3,431 videos |
| **WildDeepfake** | Test (real-world fakes) | 174 clips |
| **DeepSpeak v2** (subset) | Test (talking-face generators) | 1,200 videos (600 real, 100 fake from each of 6 generators) |
| **DF40** | Test: 24 of its 40 methods, Celeb-DF domain (face-swap, reenactment, synthesis, editing) | up to 2,000 images per class per method |
| **Celeb-DF++** | Test: 21 generators on the same real videos (controlled comparison) | 797 fake, 173 real test videos |
| **FFHQ** | Real faces for reconstruction test sets (E6) | 6,000 held-out faces |

**The 30 test sets** are Celeb-DF, DFDC, DFDCP, DFD, WildDeepfake, DeepSpeak and the 24 DF40 methods.

An important fact we found: the sets are **not independent**.
- They come from only **11 real-video sources**, and 19 of them plus Celeb-DF++ reuse about 800 Celeb-DF real videos.
- All statistics therefore resample by source cluster, not by set.

## 5. The detectors (24) and why they matter

The detectors are the **subjects** of the study. We measure separability on the test sets, then ask whether detectors behave differently because of it. Many different kinds of detector let us see whether an effect is general or specific to one family.

### Ours (6): CLIP models trained in this project
- **ViT-L/14 A1** and **A2**: 90 epochs, 3 seeds each.
- **ViT-B/16 A1**: 90 epochs.
- **ViT-B/16 A1, A2, A2f**: 12 epochs, 3 seeds each.

What the variants mean:
- **A1** is the base recipe.
- **A2** adds reconstruction negatives.
- **A2f** adds frequency-matched reconstruction negatives.

**Architecture** (Figure 2 in the paper):
- frozen OpenAI CLIP image encoder;
- only the LayerNorm parameters are trained (plus a linear head): 103,169 trainable parameters for ViT-L/14, 40,449 for ViT-B/16;
- L2-normalised features;
- a linear head with a fixed scale of 10.

**Training:**
- loss: binary cross-entropy + alignment (0.1) + uniformity (0.5);
- half of each batch is real–fake pairs from the same source video;
- optimiser: Adam;
- augmentation: JPEG, resize and blur.

### External (18): released FF++ checkpoints
- **Effort**: CLIP with an orthogonal residual subspace.
- **Forensics Adapter**: CLIP plus an adapter that learns blending boundaries.
- **SBI**: trained on self-blended images.
- **UnivFD**, linear and kNN probes: frozen CLIP features.
- **Xception**: classic CNN baseline.
- **12 DeepfakeBench detectors** (older CNNs, many frequency-based): UCF, SRM, SPSL, F3Net, CORE, RECCE, EfficientNet-B4, Capsule, FFD, CNN-Aug, Meso4, Meso4-Inception.

### How the detectors helped
- They gave us two contrasting **families**: CLIP-based models and older CNNs. The most important findings are family-specific.
- They let us test whether **rankings** change when separability is removed.
- Our own six models let us run **controlled training experiments** (Section 7 of the paper), which is impossible with fixed external checkpoints.

## 6. All experiments and techniques

There are **13 experimental analyses** in the paper.

### 6.1 Main experiments

| # | Experiment (paper section) | Technique | What it answers |
|---|---|---|---|
| 1 | **Separability probe** (§4.1–4.2) | 46 hand-crafted statistics per face crop: colour, sharpness, frequency spectrum, compression, outer border band. Gradient-boosted classifier (HistGradientBoosting); 5-fold CV grouped by **identity**, 5 repeats; bootstrap intervals; permutation null | How separable is each set without looking at the manipulation? |
| 2 | **Real-vs-real control** (§4.3, E1) | Re-encode *real* videos with the codec, size and bitrate of the set's fakes (FFmpeg), crop them the same way, probe them against their originals | Is the separability construction or generator? |
| 3 | **Official preprocessing check** (§3.3) | Run each external detector with its own official crop geometry | Is our common crop unfair to anyone? |
| 4 | **One-class degradation** (§5.1, E3) | Degrade only the reals, only the fakes, or both (JPEG 95→40, downscale 0.75→0.33), at several doses | Do detectors react to class-asymmetric quality? |
| 5 | **Context masking** (§5.2, E4) | Mask the band outside the face box, or crop to the face only | Do detectors use the background as a shortcut? |
| 6 | **Rank agreement and head-to-head** (§6.1) | Spearman correlation of detector means on low- vs high-separability sets; 36 pairwise tests; two-stage bootstrap with B = 10,000; Holm correction | Do rankings agree across set types? |
| 7 | **Matched DF40 copies** (§6.2) | Bring both classes to the same resolution, JPEG level or size | Does a single-set score depend on construction? |
| 8 | **Propensity-matched re-scoring** (§6.3, E2) | Match each fake to a real crop with the same probability of being fake given the statistics (1:1, caliper 0.2 SD); re-score all detectors; repeat with identity-grouped folds | Do scores and rankings change when separability is removed? |
| 9 | **Continuous covariate** (§6.4, E5) | Logit-AUROC regressed on separability within method families, with bootstrap over identities and generators | Is there a dose-response between separability and AUROC? |
| 10 | **Celeb-DF++ analysis** (§6.5) | Same reals and 21 generators, so differences come from the fakes only | Controlled comparison of face-swap vs reenactment |
| 11 | **Nuisance erasure** (§7.1) | Linearly remove identity, compression and resolution from the features (LEACE-style eraser), with random-concept and shuffled controls | Does erasing nuisances help? |
| 12 | **Reconstruction negatives, crossed** (§7.2, E6) | Train with SD-1.5 VAE reconstructions (A2) or VQ-f4 reconstructions; test on reconstructions from SD-1.5, SDXL and VQ | Is the gain general or autoencoder-specific? |
| 13 | **Frequency-matched negatives** (§7.3) | Replace the high frequencies (> 0.25 Nyquist) of reconstructions with those of the real frame (A2f) | Is the gain due to a frequency mismatch? |

### 6.2 Supporting checks
- **Identity overlap:** FF++ train/test overlap; ArcFace identity check that no external test set contains a training person.
- **Frame vs video AUROC.**
- **Byte-identical crop storage:** every crop is a 224×224 PNG.
- **Checkpoint hashes:** SHA-256 of every checkpoint.

### 6.3 Statistical techniques used throughout
- Identity-grouped cross-validation, so the same person never appears in train and test folds.
- Two-stage cluster bootstrap with BCa intervals: first over the 11 source clusters, then over source units within sets.
- Leave-one-cluster-out ranges.
- Permutation nulls.
- Holm correction (primary tests) and Benjamini–Hochberg correction (exploratory tests).
- Spearman and Kendall rank correlations.
- Propensity matching.
- Video-level AUROC from the mean frame probability.

## 7. Outcomes (what we found)

1. **Most test sets are separable from simple statistics.**
   - 24 of 30 sets reach AUROC ≥ 0.70 and 16 reach ≥ 0.85.
   - The sets below 0.70 are Celeb-DF, DFDCP, DFDC, DFD, DF40 FSGAN and DF40 SadTalker.
   - Grouping folds by identity matters: with video-grouped folds some values were inflated (SadTalker 0.82 → 0.67).
2. **Two sources of separability.**
   - In the 13 Celeb-DF++ reenactment and talking-face sets, re-encoding alone separates real from real at 0.72–0.87. This is construction.
   - In the full-frame face-swap sets the control is only 0.53–0.65.
   - In five DF40 synthesis and editing sets, storage explains only a quarter to two thirds. Most of the separability there is generator evidence.
3. **Our common crop slightly disadvantages external detectors on Celeb-DF** (median +2.3 points with official crops; SBI 0.850 → 0.928, matching its published 0.929). Conclusions are unchanged.
4. **Detectors react to induced differences, in family-specific directions.**
   - Our CLIP models read degradation as "fake"; many CNNs read JPEG as "real".
   - Compressing only the fakes lowers RECCE's AUROC by up to 29.8 points.
   - Degrading both classes costs up to 11 points.
5. **Background shortcut only for the CNNs.**
   - Masking the context costs 2.9 points on average.
   - For the 13 FF++-trained CNNs, the loss is larger where the border is more separable (Spearman −0.53, p = 0.003). The CLIP-based detectors show no such pattern.
6. **Rankings broadly agree between set types.**
   - Rank agreement is 0.83 [0.46, 0.90] over all 24 detectors. With one detector per family it is only 0.45 [−0.36, 0.67].
   - Six of 36 detector pairs differ significantly after Holm correction. In all six, Forensics Adapter or SBI does relatively better on low-separability sets. Which pairs survive depends on the split.
7. **Matched copies:** detector rankings are stable (Kendall τ 0.86–0.93), but single cells can move by up to 35 points.
8. **The key result: matching barely changes anything.**
   - Video AUROC changes by −0.84 points on average over 22 detectors [−1.64, +0.06]. The largest change is 1.55.
   - Rankings and pairwise gaps are unchanged, and this holds with identity-held-out folds.
9. **Within families, AUROC rises with separability for the Celeb-DF++ reenactment sets** (+0.41 logit per +0.1), but these are associations, not causes.
10. **Celeb-DF++:** recent face-swaps are not solved (best 0.79). Several detectors gain 13–16 points on the high-separability sets.
11. **Erasure does nothing specific.** A random concept or shuffled identity gives the same gain.
12. **Reconstruction negatives help on fully generated DF40 sets** (+4.5 synthesis, +10.3 editing), but the gain is **autoencoder-specific**:
    - trained on SD-1.5 reconstructions: +7.0 on SD-1.5 test reconstructions, −5.7 on SDXL;
    - trained on VQ reconstructions: +19.3 on VQ test reconstructions, −4.9 on SD-1.5.
13. **The frequency mismatch explains little** of that gain.

## 8. Core claims of the paper

1. Low-level separability should be **measured and reported per test set**, with identity-grouped folds and intervals.
2. A **same-pipeline real-vs-real control** can split separability into construction and generator parts. This is our methodological contribution for face-deepfake sets.
3. Detectors **are sensitive** to class-asymmetric low-level differences, in **family-specific directions**.
4. **Controlling** the measured statistics **does not change detector scores or rankings**. Separability alone does not explain detector rankings (a negative result).
5. Reconstruction negatives teach a **decoder-specific trace**, not general deepfake knowledge.

**What we explicitly do NOT claim:**
- no new state-of-the-art detector;
- no claim that benchmark scores are inflated;
- "leakage" only where construction is demonstrated.

## 9. Main argument in one sentence

Deepfake benchmarks contain real low-level shortcuts. We measure them, separate storage artefacts from genuine generator traces, and show that they do not overturn detector rankings, so they should be reported but not over-blamed.

## 10. Benefits of the paper

- **For benchmark builders:** a concrete checklist (Section 8 of the paper) and a control experiment to run before calling a dataset "leaky".
- **For detector researchers:** evidence that per-set scores can move with construction. They should report results with intervals and compare detectors against independent pools.
- **For the field:** a careful negative result. It prevents over-correcting benchmarks for a problem that, on current evidence, does not reorder detectors.
- **Reproducibility:** scripts, per-set tables, checkpoint hashes and settings are documented.

## 11. Tools and technology, and why

| Tool | Used for | Why |
|---|---|---|
| **Python 3.11** | All code | Standard for ML research |
| **PyTorch 2.5.1** (CUDA 12.1) | Training and running detectors | All detectors are PyTorch models |
| **open_clip, timm, Hugging Face hub** | Loading OpenAI CLIP ViT-L/14 and ViT-B/16 | Official pretrained weights, pinned revisions |
| **diffusers** | SD-1.5, SDXL and VQ autoencoders for reconstruction negatives | Standard implementation of these autoencoders |
| **insightface** (RetinaFace, ArcFace) | Face detection and cropping; identity embeddings | Same face detector for every set; identity checks for overlap and grouping |
| **OpenCV, FFmpeg** | Video decoding, resizing, re-encoding (real-vs-real control, degradation) | Exact control of codecs, bitrates and resampling |
| **scikit-learn** | Separability probe (HistGradientBoosting), grouped cross-validation, logistic regression | Fast and reliable classical ML |
| **NumPy, pandas, SciPy** | Bootstraps, statistics, tables | Standard numerical stack |
| **DeepfakeBench v1.0.1** and the official Effort, Forensics Adapter and SBI repositories | 18 external detectors with released FF++ weights | Fair comparison with published checkpoints |
| **Our 8 GB GPU (RTX 4060)**, with bf16 and gradient checkpointing | All training and evaluation | Hardware available; checkpointing makes ViT-L fit |
| **HTML builder + headless Chrome** | Paper draft and PDFs, generated from the result tables | Numbers come straight from the CSVs, with no manual copying |
| **LaTeX (IEEEtran)** | Two-column conference version (`paper/latex/`) | Standard submission format |
| **Git** | Version control (branch `paper-audit-v5`) | Track every change |

## 12. Limitations (as stated in the paper)

- Separability is not the same as leakage; the probe uses one family of statistics.
- The real-vs-real control uses median settings per set and is simulated for DF40.
- There are few independent sources (11 clusters), so intervals are wide.
- Method family and separability are confounded.
- The 0.70 cut is descriptive only, chosen after seeing results.
- Degradation tests act on crops and use 4 sets.
- Detectors are single checkpoints on a common crop; 6 of the 24 are ours.
- Training is FF++ only. The crossed-autoencoder test is at pilot scale.
- DF40 covers 24 of 40 methods. DeepSpeak is a subset. DFDC comes from its training parts.
- Software versions at run time were not logged.

## 13. Current status

- **Done:**
  - draft v5;
  - two-column PDF and LaTeX;
  - figures;
  - verified references;
  - dataset terms;
  - ethics statement;
  - authors, with Muhammad Raihan Molla as corresponding author.
- **Open:**
  - choose a venue and cut to its page limit;
  - verify or remove §7.1 and §7.3 (not re-audited from v4);
  - supervisor review;
  - compile the LaTeX on Overleaf;
  - commit.

## 14. Where everything is

| What | Where |
|---|---|
| Paper | `paper/draft_v5.html`, `paper/draft_v5.pdf`, `paper/draft_v5_twocolumn.pdf`, `paper/latex/draft_v5_overleaf.zip` |
| Builders | `scripts/102_make_draft_v5.py` (paper), `103` (LaTeX), `104` (figures), `105` (two-column PDF) |
| Model code | `src/saneclip/` (models, losses, training engine, data) |
| Results | `outputs/tables/` (phase1–phase8) |
| Audit record | `paper/PHASE1_RESULTS.md` … `PHASE8_NOTES.md`, `RECHECK_PHASE1_4.md` |
| Licences | `paper/DATASET_TERMS.md` |
