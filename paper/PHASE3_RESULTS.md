# Phase 3 results: experimental methodology

Date: 2026-12-03; §2.6 (all sets) added 2026-12-04, with corrections to §1, §2.4, §2.5 and §8. This document follows the Phase 3 plan in `paper/AUDIT_draft_v4.md`, Section D (items 3.1 to 3.5).
- The manuscript has **not** been edited.
- No manifest or data file was changed.
- New outputs are in `outputs/tables/phase3/` and `outputs/phase3/`. The official-geometry crops are in `data/processed_official/{celebdf,all}/` and, for image-sourced sets, as geometry in `outputs/phase3/official_all/crops.csv`.

## 1. Summary

| item | result | what it means for the paper |
|---|---|---|
| 3.1 official preprocessing (M13) | On Celeb-DF, every external detector scores higher with its official crop than in our harness: median +2.3 video-AUROC points, from +0.5 to +11.4; the interval excludes 0 for 10 of 16. **SBI** rises from 0.850 to 0.928 (published 0.929); **CNN-Aug** from 0.661 to 0.775. The two CLIP-224 detectors gain least (Effort +0.5, Forensics Adapter +1.0). Most of the gain is crop geometry, not resolution. **Extended to all sets (§2.6):** for the 15 non-SBI detectors the official crop changes AUROC by a small amount whose sign varies (mean +0.7 points over 29 other sets, +1.9 over the 21 Celeb-DF++ sets). For SBI the effect depends on the set: −1.1 on average over the 29 other sets (from −12.8 to +6.6), and on Celeb-DF++ it rises on 6 of the 7 face-swap sets but falls on all 14 reenactment sets (by up to −29.8). | M13 is confirmed for Celeb-DF, but the harness does **not** understate SBI everywhere; Celeb-DF was a favourable case. The clean-vs-leaky conclusions hardly move with official crops (§2.6.4): rank agreement 0.80 vs 0.83 (all 24 detectors, v1), head-to-head differences correlate 0.99. The one SBI-dependent statement that changes in size is Celeb-DF++: SBI's leaky-set drop doubles (−15.6 → −31.1 frame-level). |
| 3.2 video level | The paper's metric is already video-level except in Sections 5.7 and 5.8; video-level versions of both exist (Phase 1). On the 19 video sets (456 detector × set cells; in the 11 image sets frame = video), video-level AUROC is 2.7 points higher on average than frame-level (1.7 averaged over all 720 cells), and the detector ranking hardly changes (Spearman 0.993). | Switch 5.7 and 5.8 to video level and put frame level in an appendix. The conclusions do not change; the numbers do. |
| 3.3 identity (M11) | The 0.45 ArcFace threshold is conservative: on Celeb-DF, whose identity labels come from file names, it flags 94% of same-person pairs and none of 142,742 different-person pairs. Against the 129k FF++ training faces, no outside person reaches it. The "80% re-seen identity" reference came from face-swap fakes; the correct figure is 12.8%. An identity-disjoint FF++ test changes in-domain AUROC by −0.2 to −0.3 points for most detectors. | M11 is resolved. Report the identity-disjoint FF++ test as the main in-domain number; the official split differs by tenths of a point. |
| 3.4 detector pool (M6) | With one detector per method family, fixed before looking at the test sets (8 detectors), rank agreement between clean and leaky sets is 0.38 [−0.65, 0.57] with the Table 1 leak values and 0.45 [−0.50, 0.64] with the grouped probe. Across all 75 ways of choosing one member per family it ranges from 0.31 to 0.79. | "Fine ranking is not robust (0.27)" cannot be supported. The data cannot say whether the order of 8 independent detectors is stable. On Celeb-DF++ the same pool gives −0.26 [−0.48, +0.12]. |
| 3.5 matching (D3) | The propensity score is balanced in every set, but individual features are not: 17 of 30 sets keep ≥ 10 of 38 features with \|SMD\| > 0.1. The caliper hardly matters (kept share moves ≤ 2.2 points between 0.1 and 0.5 SD). **A logistic-regression probe still separates the matched samples in 22 of 26 sets** (e.g. Celeb-DF 0.65, DFD 0.62, DFDC 0.60), where the paper's boosted-tree probe reads about 0.50. | "Matching removes the separability" is not established: it holds only for the model family used to match. The measured null result of Section 5.7 still stands (detector comparisons do not move), but it is weaker evidence than the paper claims. |

## 2. Official preprocessing for each external detector (3.1, audit M13)

### 2.1 What was done
- **`scripts/82_official_crops.py`** re-cuts the 16,095 Celeb-DF test frames of `eval_celebdf.csv` (same 515 videos and frame indices) from the raw videos with two official geometries:
  - **DeepfakeBench** (`external/DeepfakeBench/preprocessing/preprocess.py`, `img_align_crop`, copied): 5-point similarity alignment to the ArcFace template, scale 1.3, 256 × 256 at native resolution. Used for the 12 DeepfakeBench detectors, Xception and Forensics Adapter (both 256), and Effort, which is 224 per its config and so is resized from the 256 crop.
  - **SBI** (`external/SelfBlendedImages/src/inference/preprocess.py`, `crop_face(phase='test')`): the detector box widened by 1/8 of its width and height on each side, not squared, resized to 380 × 380.
- **`scripts/83_official_eval.sh`** scores the crops with each detector's unchanged wrapper (scripts 11–14 and 50), in two variants:
  - `official`: at the official input size;
  - `geom224`: shrunk to 224 first and upsampled by the wrapper, as in the paper's harness. This variant separates crop geometry from resolution.
- **`src/saneclip/external_eval.py`** gained three optional environment variables (`SANECLIP_MANIFEST_DIR`, `SANECLIP_EVAL_SIZE`, `SANECLIP_EVAL_OUT`). With none of them set, the paper's runs are unchanged.
- **`scripts/88_official_compare.py`** builds the comparison. Intervals come from a paired bootstrap over videos, B = 2000.

**What is not official here:**
- The face detector: insightface buffalo_l (the detector that made our crops) replaces dlib with its 81-point predictor (DeepfakeBench) and RetinaFace-ResNet50 (SBI). Neither model file is on this machine; both would have to be downloaded.
- DeepfakeBench's re-detection check, which drops a frame when dlib finds no face in the aligned crop, is not applied.
- SBI keeps every face at least half the size of the largest; here only the largest face is kept, as in our pipeline.
- Published numbers are copied from the repositories' READMEs:
  - DeepfakeBench: README table, CDFv2 column, frame-level, said to come from the DeepfakeBench paper;
  - Forensics Adapter: README, frame-level CDF-v2;
  - SBI: README, FF-c23 model, CDF, video-level.

  They must be checked against the papers before citing. The Effort README has no Celeb-DF number.

### 2.2 Results (Celeb-DF, 515 videos; `phase3/official_preprocessing.md`)

| detector | published | harness frame / video | official frame / video | official − harness, video [95% CI] | of which geometry (geom224 − harness) |
|---|---|---|---|---|---|
| SBI | 0.929 (video) | 0.787 / 0.850 | 0.856 / **0.928** | **+7.8 [+5.7, +10.0]** | +6.0 [+4.2, +8.0] |
| DFB CNN-Aug | 0.703 | 0.618 / 0.661 | 0.705 / 0.775 | **+11.4 [+7.5, +15.2]** | +10.8 [+7.0, +14.6] |
| DFB FFD | 0.744 | 0.687 / 0.722 | 0.704 / 0.755 | +3.3 [+1.7, +5.0] | +3.0 [+1.6, +4.6] |
| DFB UCF | 0.753 | 0.752 / 0.799 | 0.775 / 0.828 | +3.0 [+1.5, +4.4] | +2.8 [+1.4, +4.1] |
| DFB SRM | 0.755 | 0.749 / 0.807 | 0.766 / 0.834 | +2.8 [+1.2, +4.3] | +3.1 [+1.7, +4.4] |
| DFB F3Net | 0.735 | 0.735 / 0.786 | 0.751 / 0.811 | +2.5 [+0.9, +4.1] | +2.1 [+0.6, +3.7] |
| DFB Meso4 | 0.609 | 0.504 / 0.501 | 0.527 / 0.525 | +2.4 [+0.7, +4.1] | +1.9 [+0.3, +3.6] |
| DFB CORE | 0.743 | 0.735 / 0.795 | 0.758 / 0.819 | +2.4 [+0.8, +4.0] | +2.4 [+0.8, +4.0] |
| DFB Capsule | 0.747 | 0.766 / 0.819 | 0.783 / 0.842 | +2.2 [+1.0, +3.5] | +1.5 [+0.4, +2.7] |
| DFB EfficientNet-B4 | 0.749 | 0.746 / 0.796 | 0.762 / 0.817 | +2.2 [−0.1, +4.5] | +2.4 [+0.2, +4.8] |
| DFB MesoInception | 0.697 | 0.665 / 0.708 | 0.680 / 0.728 | +2.0 [−1.4, +5.6] | +3.2 [−0.1, +6.9] |
| DFB Recce | 0.732 | 0.733 / 0.797 | 0.740 / 0.814 | +1.8 [+0.3, +3.3] | +1.9 [+0.5, +3.4] |
| DFB SPSL | 0.765 | 0.727 / 0.785 | 0.736 / 0.800 | +1.5 [−0.1, +3.1] | +0.6 [−0.9, +2.0] |
| Xception (DFB ckpt) | 0.737 | 0.745 / 0.808 | 0.747 / 0.821 | +1.3 [−0.3, +2.9] | +1.5 [−0.0, +3.0] |
| Forensics Adapter | 0.900 | 0.884 / 0.936 | 0.896 / 0.946 | +1.0 [−0.0, +2.1] | +0.8 [−0.2, +1.7] |
| Effort | — | 0.878 / 0.922 | 0.884 / 0.927 | +0.5 [−0.1, +1.2] | +0.5 [−0.1, +1.2] |

"published" is frame-level except for SBI. The official numbers are the "official frame" column, or the video column for SBI.

### 2.3 Findings
- **The harness handicaps the external detectors, and not equally.**
  - Video-level gain with the official crop: median +2.3 points; the interval excludes 0 for 10 of 16 detectors.
  - The two CLIP-224 detectors, which the harness was built around, gain least: Effort +0.5, Forensics Adapter +1.0.
  - SBI gains +7.8 and CNN-Aug +11.4. This is the bias M13 predicted: it favours the CLIP models in any CLIP-vs-CNN comparison.
- **It is mostly crop geometry, not the 224 bottleneck.** Shrinking the official crop to 224 keeps most of the gain (SBI +6.0 of +7.8; CNN-Aug +10.8 of +11.4). The paper's crop (square, 1.3 × the detector box, roll-aligned) is simply a different face framing from the one these detectors were trained on.
- **The official crops reproduce the published numbers better where the harness was far off:**
  - SBI: −7.9 under the harness, −0.1 with the official crop;
  - CNN-Aug: −8.5 → +0.3;
  - FFD: −5.6 → −4.0;
  - SPSL: −3.8 → −2.9;
  - Meso4: −10.5 → −8.3.

  Overall, 10 of 15 published numbers are within 2 points with the official crop, against 9 of 15 under the harness: several DeepfakeBench detectors already matched closely under the harness and now land 1–3.6 points above.
- **Meso4 stays far below its published number**, and it is also near chance in-domain (FF++ test video AUROC 0.553). That points to the checkpoint, not the preprocessing. The released v1.0.1 weights may not be the weights behind the README table; the README says its table comes from the paper.
- **Effect on the paper's Celeb-DF ranking.** With official crops, SBI (0.928) is level with Effort (0.927) and close to L14 A1 (0.940, mean of three seeds) and Forensics Adapter (0.946). The DeepfakeBench CNNs stay at 0.53–0.84. So "CLIP-based detectors beat CNN detectors" holds against the DeepfakeBench CNNs on Celeb-DF but **not against SBI**.

### 2.4 Consequences for other sections
**Correction (after §2.6).** An earlier version of this section said "every number involving SBI is probably understated on all 30 sets". **That was wrong.** It generalised from Celeb-DF. The all-set rerun (§2.6) shows that the official crop changes SBI's AUROC up on some sets and down on others. Both the earlier statement and the corrected one are kept here so the change is visible.

What the rerun shows for the statements listed earlier:
- **Head-to-head pairs with SBI:** "SBI − DFB ucf" stays Holm-significant: +9.8 [+4.4, +20.7] → +11.6 [+5.9, +28.8] (v1).
- **Celeb-DF++ "SBI −15.6 points on leaky sets":** it becomes larger, not smaller: −31.1 [−34.1, −28.2] frame-level with the official crop.
- **SBI's place in the rank analyses:** it moves, but the rank-agreement point estimates change by at most 0.09; the best-case member choice of the one-per-family pool changes by up to 0.14 (§2.6.4).
- **The coarse ranking result** ("CLIP above CNN on both groups"): on Celeb-DF, SBI with its official crop is level with the CLIP detectors (§2.3). On most other sets its official-crop AUROC is equal to or lower than under the harness, so the statement holds there.

### 2.5 What was not done, and what it needs
- **Correction:** this section said earlier that DFD, DFDC, DFDCP, WildDeepfake and DeepSpeak "have raw videos in `data/lists/`". The lists exist, but the files are not on this machine:
  - **DFD, DFDC:** raw videos absent;
  - **DeepSpeak:** videos deleted after cropping;
  - **DFDCP:** extracted full frames are present (`Datasets/deepfake-benchmark-dfdcp/`);
  - **WildDeepfake:** the supplied face images are present (`Datasets/Wild deepfake/test/`).

  §2.6 therefore uses the best source available per set; true official crops exist only for Celeb-DF and Celeb-DF++.
- **Fully official detection** needs two model files that are not on this machine: dlib's `shape_predictor_81_face_landmarks.dat` (DeepfakeBench) and RetinaFace `resnet50_2020-07-20` (SBI). **Downloading them needs your approval.**

### 2.6 All sets (3.1 extended)

#### 2.6.1 What was done
- **`scripts/89_official_crops_all.py`** builds the official geometries (DeepfakeBench and SBI, §2.1) for every test frame used in the re-analyses. That is 131,914 unique frames:
  - all frames of the 24 DF40 sets, WildDeepfake, DeepSpeak and the 21 Celeb-DF++ sets;
  - DFD, DFDC and DFDCP thinned to ≤ 8 frames per video;
  - plus `celebdf_calib`, the same thinning of Celeb-DF, used for calibration.

  The geometry is estimated from one of three sources:

  | source | sets | how close to official |
  |---|---|---|
  | raw video | Celeb-DF++ (21) | official geometry from the raw frame; detector still insightface (§2.1) |
  | original image | DFDCP (full frames), WildDeepfake (supplied face images) | official geometry; WildDeepfake images are already tight face crops, so on average 20% of the official DeepfakeBench crop lies outside the image and is filled with black |
  | our 224 crop | DFD, DFDC, DeepSpeak, 24 DF40 sets | **approximation**: the face is re-detected inside our own 224 crop, which is padded with black. On average 8.4% of the DeepfakeBench crop and 1.6% of the SBI crop fall outside our crop and are black |

  610 frames had no face detected; their box is the whole supplied image. On no set is the fallback share above 2%.
- To save disk space, image-sourced crops are stored only as geometry and cut on the fly (`src/saneclip/official_crops.py`). Video-sourced crops are saved as PNG (`data/processed_official/all/`).
- **`scripts/90_official_eval_all.sh`** scores the crops with all 16 external detectors at their official input size, using each detector's unchanged wrapper.
- **`scripts/91_official_split_compare.py`** compares the harness and official scores on the same frames, per set (paired video bootstrap, B = 1000). It also checks the approximation on Celeb-DF.
- **Scripts 73 and 78** are rerun with `--preds official`, which swaps in the official-crop predictions of the 16 external detectors. Celeb-DF uses its true official crops (§2.2). The paper's own models and UnivFD are unchanged. For a like-for-like comparison, script 73 is also rerun on the same frame subset with harness predictions.

#### 2.6.2 How good is the approximation? (Celeb-DF, `phase3/official_calibration.md`)
On Celeb-DF, true official crops (from the raw video) and the approximation (re-cut from our 224 crops) can both be scored.
- **Frame scores:** the two correlate 0.86 for SBI and 0.90–0.98 for the other 15 detectors.
- **Size of the effect:** the approximation recovers only part of the true official-vs-harness change. Across detectors the median recovered share is about 0.5 (range −0.2 to 1.4). For SBI it recovers +4.0 of +7.3 points.
- **Consequence:** on the 27 sets built from our 224 crops (DFD, DFDC, DeepSpeak, 24 DF40), the differences in §2.6.3 probably **understate the size** of the true official effect, roughly by half. The approximation cannot tell whether the **sign** would also hold with true official crops. Only Celeb-DF and Celeb-DF++ use true official geometry.

#### 2.6.3 Per-set effect (`phase3/official_all.md`, `official_all.csv`)
Video AUROC, official − harness, on the same frames (points). 50 sets × 16 detectors = 800 cells. The interval excludes 0 in 228 cells upward and 117 downward.

| detector | 29 other sets: mean (median) | cells up / down (CI excludes 0) | 21 Celeb-DF++ sets: mean (median) | cells up / down |
|---|---|---|---|---|
| **SBI** | **−1.1 (−0.2)** | 5 / 10 | **−12.2 (−15.4)** | 4 / 13 |
| Effort | +0.4 (−0.4) | 6 / 9 | +1.5 (+1.6) | 7 / 0 |
| Forensics Adapter | +0.5 (−0.2) | 9 / 6 | +0.8 (+1.0) | 4 / 1 |
| Xception (DFB ckpt) | +1.2 (+0.3) | 8 / 4 | +1.8 (+1.9) | 6 / 0 |
| 12 DeepfakeBench detectors, range of means | +0.2 to +1.6 | — | +0.3 to +4.1 | — |

For SBI, the 29 other sets split as follows:
- **largest drops:** FaceDancer −12.8 [−14.3, −11.1], MidJourney −9.0, TPSM −6.4, e4e −5.0, InSwap −4.1;
- **largest gains:** StyleGAN-XL +6.6, StyleGAN3 +5.7, DFD +3.2, StyleCLIP +3.2, DFDCP +2.7;
- **no change:** DFDC, DeepSpeak and WildDeepfake are within ±0.3.

**SBI on Celeb-DF++, split by family.** These are true official crops from the raw videos.

| family | sets | official − harness, video AUROC |
|---|---|---|
| face-swap | 7 | up on 6: GHOST +11.1, UniFace +7.1, HifiFace +4.1, InSwapper +2.0, MobileFaceSwap +1.5, BlendFace +0.7; down on SimSwap −19.6 |
| reenactment / talking-head | 14 | down on all 14, from −4.7 (FLOAT) to −29.8 (Real3DPortrait) |

On 13 of the 14 reenactment sets, SBI's official-crop AUROC is below 0.5, as low as 0.16 on MCNET and TPSMM: it scores these fakes as more real than the real videos.
- **The real videos are not the cause:** the real Celeb-DF++ videos are those of Celeb-DF, and their mean official-crop score is the same in both (0.36 vs 0.37).
- **The fakes' scores fall:** mean scores of 0.16–0.29 with the official crop.

SBI was trained on self-blended images, which carry face-swap blending boundaries. With its own, tighter crop it separates face-swaps better and reenactment worse than with the wider harness crop. This is an observation; its mechanism was not tested.

#### 2.6.4 Do the clean-vs-leaky conclusions change? (`phase3/hier_subset_{harness,official}/`, `phase3/celebdfpp_official/`)
Both runs use the same frame subset. On that subset the harness rank agreements equal the full-frame Phase 1 values to two decimals.

**Rank agreement, clean vs leaky** (Spearman of detector mean AUROC, BCa 95%):

| pool | v1 harness | v1 official | v2 harness | v2 official |
|---|---|---|---|---|
| all 24 | 0.83 [0.68, 0.91] | 0.80 [0.63, 0.89] | 0.84 [0.64, 0.92] | 0.79 [0.58, 0.90] |
| independent 19 | 0.78 [0.66, 0.88] | 0.71 [0.56, 0.82] | 0.82 [0.69, 0.92] | 0.73 [0.61, 0.87] |
| paper top 9 | 0.27 [−0.18, 0.57] | 0.32 [−0.05, 0.70] | 0.17 [−0.38, 0.38] | 0.17 [−0.34, 0.37] |
| one per family 8 | 0.38 [−0.65, 0.57] | 0.40 [−0.14, 0.67] | 0.45 [−0.36, 0.69] | 0.40 [−0.32, 0.62] |
| one per family 8, 75 member choices (min–max) | 0.31–0.79 | 0.31–0.71 | 0.31–0.81 | 0.31–0.67 |

**Head-to-head pairs** (clean − leaky difference of A − B, 36 pairs):
- The harness and official differences correlate 0.991 (v1) and 0.979 (v2). The sign changes in 3 (v1) and 2 (v2) pairs, all of them with intervals that include 0 in both runs.
- Holm-significant pairs: 5 → 4 (v1) and 4 → 5 (v2).
- **v1:**
  - lose Holm significance: "L14 A2 recon − SBI" (p_Holm 0.03 → 0.16) and "Forensics Adapter − B16 A1" (0.02 → 0.12);
  - gain it: "Effort − UnivFD linear" (0.42 → 0.02).
- **v2:**
  - gain it: "L14 A1 − SBI" (0.13 → 0.02) and "SBI − B16 A1" (1.00 → 0.02);
  - lose it: "Effort − Forensics Adapter" (0.02 → 0.53).
- In every one of these pairs the estimate itself moves by ≤ 3.6 points. The changes are at the Holm threshold, not reversals.
- Flagged pairs (sign flip and Holm-significant): 3 → 2 (v1), 2 → 1 (v2).

**Leak-dependence model (4a, 4b):** no detector is Holm-significant in either run. SBI's slope:
- 4a: −0.105 → −0.169 (v1), −0.162 → −0.214 (v2);
- 4b: −0.238 → −0.389 (v1).

So with its official crop, SBI loses more on leaky sets.

**Celeb-DF++** (`celebdfpp_official/celebdfpp_ci.md`, second interval with generators resampled):
- **SBI gap, leaky − clean, frame-level, leak v1:** −15.6 [−30.2, −1.0] (harness) → **−31.1 [−50.1, −10.9]** (official).
- **One-per-family rank agreement, video-level:**
  - leak v1: −0.26 [−0.64, +0.48] → −0.29 [−0.71, +0.50];
  - leak v2: −0.29 → −0.24.
- **Top-9 pool, video-level, leak v1:** +0.45 → −0.07. This pool contains SBI.

#### 2.6.5 Reading
- **M13 holds in a narrower form.** The harness crop is not the detectors' own, and that changes their AUROC set by set. For the 15 non-SBI detectors the net effect is small (≈ +1 point) and mostly positive. For SBI it is large and goes in both directions.
- **The paper's main clean-vs-leaky conclusions do not depend on the harness.**
  - Rank-agreement point estimates move by ≤ 0.09; the best-case member choice of the one-per-family pool, by up to 0.14.
  - Head-to-head differences correlate 0.98–0.99 between the two runs.
  - No leak slope becomes significant.
  - The changes that do happen are individual pairs crossing the Holm threshold, and they should be reported as such.
- **SBI needs its own sentence in the paper.**
  - Its Celeb-DF number is 7.8 points too low under the harness.
  - Its Celeb-DF++ reenactment numbers are 5–30 points too high.
  - Any SBI number in the manuscript should be reported with the official crop, or carry this caveat.
- **Limits:**
  - On 27 of the 50 sets the official crop is approximated from our 224 crops, and the approximation recovers only about half of the true effect on Celeb-DF.
  - The face detector is insightface, not dlib or RetinaFace.
  - A fully official rerun of those 27 sets needs the raw DFD, DFDC, DeepSpeak and DF40 data, which are not on this machine, and the two detector model files (download needs your approval).

## 3. Video-level evaluation (3.2)

**Where the paper uses each unit:**
- Its stated metric is video-level AUROC from the mean frame score (Section 3), and Tables 1–4 and Section 5.6 use it.
- Frame-level is used in **Section 5.7** (matched re-scoring) and **Section 5.8** (Celeb-DF++).
- Video-level versions of both exist from Phase 1 (`phase1/matched_ci.md`, `phase1/celebdfpp_ci.md`).
- The leak probes are crop-level by construction (features per crop, folds grouped by person or video). The paper should say so.

**How much the unit matters** (`scripts/86_frame_vs_video.py`, `phase3/frame_vs_video.md`):
- **The 19 video sets** (the 11 image sets have one crop per "video"):
  - Video-level minus frame-level AUROC: mean +2.68 points, 5th–95th percentile −0.15 to +6.53. Video is lower than frame in 30 of 456 cells.
  - Per-set detector ranking, frame vs video: Spearman 0.92–1.00.
  - The best detector changes in 4 of 19 sets: Celeb-DF, WildDeepfake, DeepSpeak, LIA.
- **Detector means over all 30 sets:** Spearman frame vs video 0.993, Kendall 0.964.
- **Section 5.7:** mean change from matching is −0.73 [−4.14, +0.24] frame-level and −0.84 [−1.64, +0.06] video-level; the conclusion is the same.
- **Section 5.8, Table 1 split:**
  - rank agreement clean vs leaky (22 detectors): 0.18 frame-level, 0.09 video-level;
  - Holm-significant head-to-head pairs: 32 / 13 at frame level, 32 / 11 at video level (generators fixed / resampled).

**Reading:** no conclusion depends on the unit, but the reported numbers do. Use video level in 5.7 and 5.8 and move frame level to an appendix.

## 4. ArcFace threshold and identity-disjoint FF++ test (3.3, audit M11)

`scripts/85_identity_threshold.py` → `phase3/identity_threshold.md`, `identity_pairs.csv`, `ffpp_identity_disjoint.csv`, `ffpp_test_identity_maxcos.csv`. It uses the same embedding call as scripts 59 and 60: buffalo_l, middle crop of each video, 48-pixel border.

### 4.1 The threshold, checked on known identities
| labelled set | videos | people | same-person pairs ≥ 0.45 | different-person pairs ≥ 0.45 | ≥ 0.35 | EER threshold | rank-1 |
|---|---|---|---|---|---|---|---|
| Celeb-DF reals (identity from file name) | 539 | 59 | 93.7% | 0 of 142,742 | 99.5% / 0 | 0.28 | 100% |
| DFD reals (actor from file name; two-person scenes removed) | 327 | 21 | 51.7% | 0.13% | 53.1% / 0.17% | — | 93.9% |

- **Celeb-DF is a clean validation set.** At 0.45 it gives no false matches and 94% sensitivity.
- **DFD's labels are not reliable at this level.** A "different-person" pair reaches 0.85 and half the same-actor pairs fall below 0.25. DFD scenes contain more than one person beyond the two-person scenes removed, so the largest face is not always the named actor. It is reported but not used to set the threshold.
- **The statistic that scripts 59 and 60 actually use** is the maximum over all 129k FF++ training faces. For the 866 labelled people, who are not in FF++:
  - share ≥ 0.45: **0%** (largest value 0.38 for Celeb-DF, 0.41 for DFD);
  - share ≥ 0.35: 2%.

  So 0.45 has a near-zero false-match rate even after taking the maximum over a large gallery; 0.35 would flag about 2% of strangers.

### 4.2 The "80% of FF++ train reals match another train video" reference
Script 59 excluded only the crops with the same `source_video_id`. In FF++, the Deepfakes or FaceSwap fake `x_y` has source `x` but shows the face of `y`. The person of real video `y` therefore stayed in the gallery under another ID.

| gallery for train real video y | share ≥ 0.45 | median max cosine |
|---|---|---|
| script 59 rule (exclude same source id) | 78.5% | 0.54 |
| also exclude every crop that shows or involves y | 12.8% | 0.30 |
| real crops of other videos only | 12.8% | 0.26 |

The corrected 12.8% matches the FF++ val and test baselines (14.9% and 13.7%, `identity_overlap.md`): about one FF++ video in eight shows a person who is also in another FF++ video. The reference row in `identity_overlap.md` should be replaced.

### 4.3 Identity-disjoint FF++ in-domain test
- **Flagged people:** 18 of 131 FF++ test reals match a train person at ≥ 0.45 (20 at 0.35; 17 against train reals only).
- **What is removed:** the flagged reals and every fake that shows or involves them, leaving 515 of 653 test videos.
- **Interval:** percentile CI from resampling the 70 test pairs, B = 2000.

| rule | detector-seed columns | median change (points) | range | change interval excludes 0 |
|---|---|---|---|---|
| all train crops, 0.45 | 34 | −0.24 | −2.46 to +0.39 | 4: CNN-Aug −2.5 [−4.7, −0.6], EfficientNet-B4 −0.5, FFD −0.4, UCF −0.3 |
| all train crops, 0.35 | 34 | −0.28 | −2.38 to +0.33 | 4 |
| train reals only, 0.45 | 34 | −0.22 | −2.72 to +0.43 | 4 |

- **Our models** change by −0.2 to −0.3 points, and every interval contains 0. Example: L14 A1 seed 1 goes from 0.9830 to 0.9802, change −0.28 [−0.95, +0.29].
- **Reading:** identity overlap inflates FF++ in-domain AUROC by at most a few tenths of a point, except for CNN-Aug. This confirms M11; the manuscript's "-0.14 to -0.25" should read "-0.14 to -0.25 AUROC points".
- **For the paper:** report the identity-disjoint subset as the main in-domain number and the official split second, as the audit proposed.

## 5. Detector pool for the rank analyses (3.4, audit M6)

### 5.1 The pool, fixed without the test sets
One detector per method family, chosen in `scripts/73_hier_bootstrap.py` (`POOL_FAM8`):
- **Taken as given:**
  - our main model L14 A1, seed-averaged (the paper's main model);
  - Effort;
  - Forensics Adapter;
  - UnivFD, its official linear head;
  - SBI.
- **One per DeepfakeBench family**, the member with the highest **FF++ in-domain test** video AUROC (FF++ is not one of the 30 test sets):
  - naive: Xception (0.984), ahead of EfficientNet-B4 0.971, MesoInception 0.779, CNN-Aug 0.774 and Meso4 0.553;
  - spatial: UCF (0.988), ahead of Recce 0.985, CORE 0.984, FFD 0.981 and Capsule 0.906;
  - frequency: F3Net (0.9885), ahead of SRM 0.984 and SPSL 0.976.
- **The margins within families are tiny** (0.001–0.004), so the analysis is also run over all 75 ways of choosing one member per family.

### 5.2 Results (two-stage bootstrap, BCa 95%, B = 2000; `phase1/hier_v1.md` and `hier_v2.md`, section 1)

| detector pool | leak v1 (Table 1) | leak v2 (grouped probe) |
|---|---|---|
| all 24 (paper) | 0.83 [0.69, 0.91] | 0.83 [0.48, 0.90] |
| paper's "top 9" | 0.27 [−0.17, 0.60] | 0.17 [−0.37, 0.42] |
| **one per family (8)** | **0.38 [−0.65, 0.57]** | **0.45 [−0.50, 0.64]** |
| same, Kendall τ-b | 0.21 [−0.52, 0.36] | 0.29 [−0.50, 0.50] |
| all 75 member choices: median / min / max | 0.62 / 0.31 / 0.79 | 0.60 / 0.31 / 0.76 |

Celeb-DF++ (Section 5.8), with the same pool added to `scripts/78_celebdfpp_ci.py` (`phase1/celebdfpp_ci.md`). Intervals are given as [generators fixed] / [generators resampled]:

| split | frame | video |
|---|---|---|
| leak v1 | −0.21 [−0.48, +0.07] / [−0.69, +0.45] | −0.26 [−0.48, +0.12] / [−0.64, +0.48] |
| leak v2 | −0.21 [−0.43, +0.24] / [−0.62, +0.52] | −0.29 [−0.43, +0.19] / [−0.62, +0.48] |
| family | −0.21 [−0.57, +0.05] / [−0.71, +0.24] | −0.21 [−0.50, +0.12] / [−0.71, +0.26] |

On Celeb-DF++ the same pool gives a negative point estimate whose intervals include 0. The paper's "top 9" (+0.45 to +0.57 at video level) is not reproduced with independent detectors. The rest of `celebdfpp_ci.md` is unchanged (checked by diff).

### 5.3 Reading
- **With 8 independent detectors, the interval runs from strongly negative to moderately positive.** The data cannot establish whether the fine order is stable. The estimate also depends on which member of each family is chosen (0.31 to 0.79).
- **The reversals are not ties.**
  - Within the pool, only 5 of 28 pairs (clean) and 3 of 28 (leaky) are within 1 point of each other.
  - The large moves are **UnivFD linear** (8th on clean sets, 3rd on leaky) and **SBI** (4th on clean, 8th on leaky).
  - Both follow the family confound (C4). The leaky sets are mostly synthesis, editing and reenactment, where the GAN-trained UnivFD is strong and the blending-trained SBI is weak.
  - SBI's rank is further affected by the harness handicap of §2.
- **The other outputs of script 73 are unchanged.** It was rerun with the new pool; sections 2–4 of `hier_v1.md` and `hier_v2.md` are identical to before (checked by diff). Backups are in `outputs/tables/phase1/before_phase3/`.
- **Defensible wording:** "With eight independent detectors (one per method family, chosen on FF++), rank agreement between clean and leaky sets is 0.38 [−0.65, 0.57]; the data cannot establish whether their order is stable. The largest rank changes follow detector family (UnivFD, SBI)."

## 6. Matching diagnostics (3.5, audit D3)

`scripts/84_matching_diagnostics.py` → `phase3/matching_diagnostics.md`, `matching_smd.csv`, `matching_caliper.csv`, and overlap plots in `outputs/phase3/matching/` (`overlap_all.png` plus one plot per set). It works on the paper's own matched samples (`outputs/matched_eval/`). Script 61 does not save the pairs. As a consistency check, the propensity model was refitted; after sorting, the matched fake and real logits agree within the 0.2-SD caliper in every set.

### 6.1 How much is kept
- **The method**, which the paper should state: 1:1 greedy nearest neighbour without replacement, random order of fakes, a ±40-neighbour search window, and a caliper of 0.2 SD of the logit.
- **Kept share of fakes:**
  - 0.81 for Celeb-DF, 0.94 for DFD, 0.93 for DFDC, 0.66 for DFDCP;
  - **below 0.2 in 8 sets**: StyleCLIP 0.02, CollabDiff 0.04, e4e 0.07, SD 2.1 0.12, PixArt 0.12, StyleGANXL 0.16, StyleGAN3 0.16 and MidJourney 0.18.

  The four sets with fewer than 150 pairs (CollabDiff, MidJourney, e4e and StyleCLIP) are not re-scored.
- **Videos kept per class** (the independent unit) are in the table, for example HeyGen 48/51 fake and 44/50 real videos, and WildDeepfake 79/81 and 86/93.

### 6.2 Balance
- **The propensity logit is balanced in every set:** |SMD| ≤ 0.13 after matching (≤ 0.05 in 25 of 30 sets) and variance ratio 1.00–1.14.
- **Individual features are not.** 17 of 30 sets keep 10 or more of the 38 matching features with |SMD| > 0.1.
  - Celeb-DF: 35 of 38, largest 0.43, mean |SMD| 0.31 (0.44 before matching).
  - FSGAN: 36 of 38. InSwapper: 33 of 38.
  - The rank-based check agrees: the best single feature still separates matched Celeb-DF at AUROC 0.62.
- **Overlap:** the share of fakes whose logit lies inside the range of the real logits is 6% (StyleCLIP), 43% (e4e), 53% (MidJourney), 61% (PixArt) and 72% (StyleGAN3), and ≥ 0.9 elsewhere. In these sets the matched AUROC describes a small, unrepresentative part of the fakes.
- **The held-out border check is not independent.** The 8 border features are predicted from the 38 matching features with cross-validated R² 0.84–0.95.

### 6.3 Caliper sensitivity (0.1 / 0.2 / 0.5 SD)
- **Kept share moves by at most 2.2 points** (MidJourney; ≤ 1.2 elsewhere). It is limited by overlap and by 1:1 matching without replacement, not by the caliper.
- **Post-matching probes and the mean detector change move little.** The median range across the three calipers is 0.03 AUROC for the probes and 0.15 points for the mean detector change; the largest is 0.73 points (FOMM). The exception is the HeyGen all-feature probe: 0.51, 0.60 and 0.68 at calipers 0.1, 0.2 and 0.5. The caliper is not what drives Section 5.7.

### 6.4 The post-matching probe depends on the model (new finding)
`scripts/87_matching_probe_check.py` → `phase3/matching_probe_check.md`.
- **Method:** the paper's matched samples (26 sets with at least 150 pairs) are re-probed with a standardised logistic regression, a model family that was not used for matching. Folds are the same GroupKFold by video. The null is 100 permutations of labels between videos; the floor is p = 0.0099.

| set | paper's probe (HGB, 46 features) | logistic regression (46) | permutation null 95th pct | p |
|---|---|---|---|---|
| Celeb-DF | 0.498 | **0.646** | 0.548 | 0.01 |
| DFD | 0.550 | 0.621 | 0.538 | 0.01 |
| DFDC | 0.511 | 0.599 | 0.545 | 0.01 |
| DFDCP | 0.510 | 0.583 | 0.555 | 0.02 |
| FSGAN | 0.540 | 0.653 | 0.544 | 0.01 |
| InSwapper | 0.572 | 0.716 | 0.554 | 0.01 |
| HeyGen | 0.629 | 0.925 | 0.640 | 0.01 |
| StyleGAN3 | 0.630 | 0.888 | 0.549 | 0.01 |
| DeepSpeak / FaceDancer / SimSwap / WildDeepfake | 0.44 / 0.52 / 0.43 / 0.45 | 0.53 / 0.56 / 0.54 / 0.55 | 0.55–0.58 | 0.08–0.19 |

- **Counts:** the logistic regression reaches AUROC ≥ 0.60 in 19 of 26 matched sets, and exceeds its permutation null (p ≤ 0.05) in 22 of 26. The paper's probe reaches ≥ 0.60 in 7.
- **Why:** matching on a boosted-tree propensity score balances what a boosted-tree probe can see. A small linear shift spread over many correlated features survives, as the SMDs in §6.2 show, and a linear model finds it.
- **Consequences for Section 5.7:**
  - The statement "after matching the sets are no longer separable (probe ≈ 0.5)" is true only for the probe that matches the matching model. It should not be made.
  - The measured result, that matching changes detector AUROC and rankings very little (Phase 1 §8), still stands. But the matched samples are still separable, so it is weaker evidence that "detectors do not depend on the matched statistics" than the paper suggests.
  - A stronger version would match on covariate balance directly (for example per-feature calipers, or a propensity from several model families) and then re-score. That is a Phase 4 experiment; it has not been run.

## 7. Files

**New scripts:**
- `82_official_crops.py`
- `83_official_eval.sh`
- `84_matching_diagnostics.py`
- `85_identity_threshold.py`
- `86_frame_vs_video.py`
- `87_matching_probe_check.py`
- `88_official_compare.py`
- `89_official_crops_all.py`, `90_official_eval_all.sh`, `91_official_split_compare.py` (§2.6)
- `src/saneclip/official_crops.py`: official crops cut on the fly from stored geometry (§2.6)

**Changed:**
- `src/saneclip/external_eval.py`: optional environment overrides, and it reads official-geometry manifests (`geom_kind` column); defaults unchanged.
- `scripts/73_hier_bootstrap.py`: one-per-family pool added; `--preds harness|official` and `--frames all|subset` added (defaults reproduce Phase 1); other statistics identical.
- `scripts/78_celebdfpp_ci.py`: the same pool added; `--preds official` added.

**Outputs:**
- `outputs/tables/phase3/`
- `outputs/phase3/official/{manifests,v1_native,v2_geom224}/`
- `outputs/phase3/matching/`
- `data/processed_official/celebdf/{dfb,sbi}/`: 32,190 PNG crops.
- `outputs/phase3/official_all/`: membership, geometry table (`crops.csv`), manifests, scores, per-set official predictions (`E0/`), visual check (`checks/crop_check.png`).
- `data/processed_official/all/{dfb,sbi}/`: Celeb-DF++ official crops (from video).
- `outputs/tables/phase3/official_all.{md,csv}`, `official_calibration.{md,csv}`, `hier_subset_{harness,official}/`, `celebdfpp_official/`.

**Backups:** `outputs/tables/phase1/before_phase3/`.

**Logs:**
- `outputs/phase3_official_crops.log`
- `phase3_official_eval.log` and `phase3_official_eval2.log` (the first run stopped on a Windows memory-commit error when several jobs ran at once; the second skipped the detectors already done)
- `phase3_matching.log`
- `phase3_matching_probe.log`
- `phase3_identity.log`
- `phase3_hier_v1.log` and `phase3_hier_v2.log`
- `phase3_celebdfpp.log`
- `phase3_official_eval_all.log` and `phase3_official_eval_all2.log` (the first chain stopped at DeepfakeBench Recce without a traceback; the second skipped the detectors already done and ended with exit 0)
- `phase3_hier_{v1,v2}_subset_{harness,official}.log`

## 8. Still open
1. **Official preprocessing on all sets: done (§2.6)**, with true official geometry only for Celeb-DF and Celeb-DF++. What remains:
   - true official crops for DFD, DFDC, DeepSpeak and DF40, which needs their raw data (not on this machine);
   - fully official detection, which needs the dlib and RetinaFace model files (**download needs approval**).
2. **SBI results re-checked (§2.4, §2.6.4).** The manuscript's SBI numbers need the official-crop values or a caveat, notably on Celeb-DF and Celeb-DF++.
3. **Section 5.7 with balance-based matching**, and a probe from another model family as the post-matching check (Phase 4).
4. **Still open from Phase 2:**
   - the B ≥ 10,000 head-to-head rerun;
   - GenD's DFDC split;
   - the provenance table's descriptive columns;
   - identity grouping for WildDeepfake and DeepSpeak.
5. **Manuscript edits:** none applied.
