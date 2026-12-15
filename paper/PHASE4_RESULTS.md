# Phase 4 results: additional experiments E1–E6

Date: 2026-12-04. This document reports the six experiments of `paper/AUDIT_draft_v4.md`, Section E.
- The manuscript has **not** been edited, and nothing is committed.
- No existing manifest, prediction file or checkpoint was changed.
- New outputs:
  - tables in `outputs/tables/phase4/`;
  - working files in `outputs/phase4/`;
  - new crops in `data/processed_phase4/e1/` (E1) and `data/processed/ffpp_recon_vq/`, `data/processed/aligned/recon224_{sd15,vq}/` (E6);
  - new checkpoints in `outputs/E6/A2vq/seed{0,1,2}/`.
- Downloads: only the two autoencoders the user approved for E6 (`stabilityai/sd-vae-ft-mse`, `CompVis/ldm-celebahq-256` vqvae). The dlib/RetinaFace files are still not downloaded.

Every result below is reported as it came out, including where it weakens or contradicts the paper.

## 1. Summary

| exp. | question | result | consequence for the paper |
|---|---|---|---|
| E1 same-pipeline real control | Does the processing alone (no generator) make reals separable from reals? | **Yes, often as much as real-vs-fake.** Re-encoding Celeb-DF reals the way each Celeb-DF++ set's fakes are stored gives probe AUROC 0.53–0.65 for the full-frame face-swap sets but 0.74–0.87 for the square reenactment/talking-head sets, which is about equal to their real-vs-fake probe (0.57–0.92). In DF40, the resize-only approximation gives 0.62–0.84 for five sets (real-vs-fake ≥ 0.985), but 0.88–0.97 for heygen, MidJourney and whichfaceisreal. | In the reenactment sets the probe's "leak" can be explained entirely by construction (storage format, size, bitrate). It is not evidence of generator traces there. The paper's separability measure mixes C5 categories 2 and 3; E1 gives the per-set split. |
| E2 source-held-out | Do conclusions change when no person sits in two folds? | **No.** Identity-grouped matching gives detector AUROC changes that correlate 0.93 with the video-grouped ones (572 cells); mean \|change\| 2.29 vs 2.52; matched ranking Kendall τ 0.96. A logistic probe still separates the matched samples (e.g. Celeb-DF 0.64, DiT 0.74, StyleGAN3 0.90). | The matched re-scoring result and the Phase 3 caveat (matching removes the gap only for the model used to match) both hold under source-held-out folds. |
| E3 dose-response | Do detectors respond to a one-class quality change, and is that a shortcut or plain quality sensitivity? | **Both.** At the strongest doses, the one-class arms move AUROC by 9.1–9.6 points on average (CI excludes 0 in 170 and 162 of 192 cells), the symmetric arm by 5.7 (138 of 192). The direction depends on the detector: our CLIP models and UnivFD-linear (downscale) treat degradation as "fake"; most CNN detectors treat JPEG as "real". | The injection result is real, but part of it is general quality sensitivity (arm "both" is not ≈ base). The paper must report the symmetric arm and call the effect a sensitivity to class-asymmetric quality, with direction per detector. |
| E4 border / face-only views | Do detectors use context outside the face, preferentially where the border leaks? | **Only the FF++-trained CNNs.** Masking the border lowers AUROC by 2.9 points on average and cropping to the face by 1.0. For the 13 DeepfakeBench/Xception CNNs the loss is larger where the border leaks more (Spearman −0.53, p = 0.003; 6 detectors individually p < 0.01). For the CLIP-based detectors, SBI and Forensics Adapter there is no such pattern (+0.27, p = 0.14). An earlier "DFDC outlier" was a grouping bug in the comparison script, now fixed (§5.2). | The shortcut claim is supported for the FF++-trained CNNs and not for the CLIP-based detectors. The paper must scope it by detector family. |
| E5 within-family | Is the separability effect present inside one method family? | **In reenactment, yes; in face-swap, no.** Celeb-DF++ reenactment (14 sets, same reals): +0.405 logit per +0.1 leak, identity CI [+0.32, +0.51], with generators resampled [+0.22, +0.82]. Face-swap: +0.11, CI includes 0. Pooled over all sets: reenactment +0.34 [+0.15, +0.62], face-swap −0.06 [−0.22, +0.07]. | The separability effect is not just a family confound in reenactment. Combined with E1, though, the reenactment leak is largely construction, and within a family leak may still track generator quality. |
| E6 crossed autoencoders | Are reconstruction-negative gains a decoder fingerprint or a generic trace? | **Mostly a decoder fingerprint.** A2 trained on SD-1.5 reconstructions: +7.0 on SD-1.5 reconstructions, −5.7 on SDXL (the paper's aligned_224), +6.6 on VQ. A2 trained on VQ reconstructions: +19.3 on VQ, −4.9 on SD-1.5, −2.0 on SDXL. Both gain on DF40 synthesis (+2.6, +3.8) and editing (+11.7, +5.8); both lose ~1–1.5 on clean face-swaps. | "Reconstruction negatives improve generalisation" is not supported as stated. The gain does not transfer to another autoencoder, even within the SD family (SD-1.5 → SDXL). A narrower claim, about editing and synthesis sets at pilot scale, is supported. |

## 2. E1: same-pipeline real-vs-real control

**Script:** `scripts/92_real_control.py`. **Table:** `outputs/tables/phase4/e1_real_control.{md,csv}`. **Parameters per set:** `outputs/phase4/e1/params_<set>.json`.

### 2.1 Design

**Part V: Celeb-DF and the 21 Celeb-DF++ sets (raw videos available).**
1. ffprobe the set's fake videos. The median codec, frame size and bitrate define the set's "non-generative processing". Square outputs also get the median face-to-width ratio of the fake crops.
2. Re-encode every Celeb-DF real video with that processing. Square sets get pad, crop and bicubic scale to the native size first.
3. Read the original frame indices, detect and crop with the same harness as the eval crops (insightface buffalo_l, `align_crop`).
4. Run the same probe as the leak probe on original vs processed reals: 46 features, HistGradientBoosting, 5-fold grouped by real video (a frame and its processed copy are always in the same fold), 5 repeats. Also compute a group-bootstrap CI (500) and a null from 20 label swaps inside each original/processed pair.
5. Re-run the set's own real-vs-fake probe with the same code.

**Part I: the 8 DF40 sets whose fakes differ from the reals in native size or format.** The original DF40 images are not on this machine, so this part is an approximation from our 224 crops. Each crop is resized to the fakes' native size, stored in their format (and JPEG quality), and brought back to 224 the way the eval crops were. The other 10 DF40 sets that use Celeb-DF reals share native size 256 and PNG with their reals, so they have no non-generative difference to simulate.

**Check:** `outputs/phase4/e1/check_DaGAN.png` (original vs processed crop).

### 2.2 Results (probe AUROC, all 46 features)

| group | control (processing only) | real-vs-fake |
|---|---|---|
| Celeb-DF (mpeg4 877 kb/s) | 0.529 | 0.606 |
| Celeb-DF++ face-swap, full frame, h264 ~2 Mb/s (BlendFace, GHOST, HifiFace, InSwapper, UniFace) | 0.581–0.585 | 0.543–0.708 |
| Celeb-DF++ MobileFaceSwap (mpeg4) / SimSwap (h264 399 kb/s) | 0.528 / 0.645 | 0.607 / 0.646 |
| Celeb-DF++ full-frame reenactment (LivePortrait 194 kb/s, SadTalker 59 kb/s) | 0.716 / 0.859 | 0.716 / 0.838 |
| Celeb-DF++ square 256/512 talking-head and reenactment (12 sets) | 0.736–0.873 | 0.571–0.922 |
| DF40 pixart, sd2.1, CollabDiff, e4e, styleclip (approx.) | 0.621–0.836 | 0.985–0.999 |
| DF40 heygen, MidJourney, whichfaceisreal (approx.) | 0.879, 0.974, 0.967 | 0.890, 0.988, 0.862 |

**Robustness:**
- Every control is far above its label-swap null (95th percentile 0.51–0.54). With 20 permutations, p = 0.048 for every set, which is the smallest p-value 20 permutations can give.
- Dropping the file-size feature changes the controls by at most 0.04 (e4e Q75, 0.836 → 0.797). The signal is not just file size.
- The border-only probe is lower but still high in the square sets (0.67–0.84).

**Sets where the control exceeds real-vs-fake:** AniTalker (0.748 vs 0.571), EchoMimic (0.873 vs 0.735), SadTalker (0.859 vs 0.838) and whichfaceisreal (0.967 vs 0.862). This is possible because the control is a cleaner contrast: the same frames, differing only in processing. Generated content adds variance that the processing-only contrast lacks.

### 2.3 Limitations

- **CI and point estimate are on slightly different statistics.** The CI is a bootstrap of the AUROC of the 5-repeat *averaged* prediction. The point estimate is the *mean* of the 5 per-repeat AUROCs, and averaging predictions raises AUROC a little. That is why a few rows show the point estimate just below its CI (e.g. pixart 0.621 [0.631, 0.655]). Report both the same way in the paper or rerun with matched statistics. This affects interval placement only, not the conclusions.
- **The processing is a median.** Each set has one codec, size and bitrate, while the real fakes vary per video. That can make the control either easier or harder to separate than the real fakes.
- **DF40 Part I is an approximation from 224 crops.** It resizes an already-cropped face, so it cannot reproduce detection on the native image. The original DF40 images are required for a faithful control.
- **Celeb-DF crops:** EDTalk had 181 real frames without a processed crop (face not detected after processing). Those frames were dropped from that control.

### 2.4 What it means

The audit's E1 criterion: a control near 0.5 means processing alone does not separate, and a high control means construction leakage.
- **Construction leakage:** the 12 square Celeb-DF++ sets, LivePortrait, SadTalker, and in the approximation heygen, MidJourney and whichfaceisreal. In these sets the probe-measured separability is mostly or entirely construction.
- **Low control:** Celeb-DF, the Celeb-DF++ full-frame face-swaps and the five DF40 sets with a large gap. There the separability beyond the control is evidence about the generator.
- **The paper:** it currently treats probe separability as one quantity. It needs this split per set.

## 3. E2: source-held-out evaluation

**Script:** `scripts/98_source_heldout.py`. **Tables:** `outputs/tables/phase4/e2_matched_identity.{md,csv}`, `e2_matched_auroc.csv`. **Matched samples:** `outputs/phase4/e2_matched/<set>.csv`.

### 3.1 Design

Phase 1 already made the leak probes identity-grouped, and every set-level analysis already reports LOCO ranges and an estimate without the `celebdf_pool` cluster (PHASE1/PHASE3). The one trained component still split by video was the propensity model and the before/after probes of the matched re-scoring (`scripts/61`, also used by 84 and 87). E2 reruns `scripts/61` unchanged, except that every grouped split uses `cv_group` (Celeb-DF identity where readable, else source video). It also adds the logistic-regression probe of `scripts/87`.

### 3.2 Results

**Detector AUROC change from matching (572 detector × set cells):**
- The identity-grouped and video-grouped changes correlate 0.930.
- Mean |change| is 2.29 points (identity-grouped) vs 2.52 (video-grouped).
- The detector ranking on matched samples has Kendall τ 0.957.
- Every CNN detector still loses about 1 point on matched samples; the CLIP-based ones change by less than 0.4.

**Probe AUROC before matching, where identity grouping matters:**
- DFDCP falls from 0.759 to 0.582: the video-split probe partly recognised the same actors across folds.
- DFDC (0.520 → 0.597) and DFD (0.52 → 0.58) go the other way.
- Sets where each video is its own identity give identical results: WildDeepfake, DeepFaceLab, HeyGen, and the CelebA- and FFHQ-based DF40 sets.

**After matching**, the logistic probe still separates many sets, for example Celeb-DF 0.640, DFDCP 0.61, DiT 0.740, StyleGAN3 0.901.

**Pairs:** e4e now has 161 pairs; the video-grouped run had too few to score it.

### 3.3 Limitations

- WildDeepfake and DeepSpeak have no identity labels, so their groups stay per video. This was already an open item in Phase 3.
- Matching is still on the propensity model only (no balance-based matching). Also an open item.

## 4. E3: dose-response and symmetric control of the one-class injection

**Scripts:** `scripts/95_dose_response.py`, `scripts/96_e3_run.sh`. **Table:** `outputs/tables/phase4/e3_dose.{md,csv}`; the CSV has per-set values with paired video-bootstrap 95% CIs (B = 500).

### 4.1 Design

**Pool:** the four clean sets (Celeb-DF, DFDCP, DFD, DFDC), 150 real + 150 fake videos each, 4 frames per video, from the `scripts/55` base subsample. That gives 4,753 frames.

**Degradations** are applied at evaluation time through the eval-only hook `SANECLIP_EVAL_DEGRADE` in `src/saneclip/data/dataset.py`, which is off by default:
- JPEG Q ∈ {95, 85, 75, 60, 40};
- downscale-upscale factor ∈ {0.75, 0.5, 0.33}.

Every crop is scored by all 24 detectors under every dose. From those scores:
- arm **reals**: only the reals take the degraded score;
- arm **fakes**: only the fakes take it;
- arm **both**: every crop takes it.

The change is video AUROC (points) against the undegraded base.

### 4.2 Results (mean over the four sets; per-set CIs in the CSV)

- **The response is real and mostly monotone.**
  - At the strongest doses (JPEG 40 and factor 0.33), the per-set change has a CI excluding 0 in 170 of 192 cells (reals arm), 162 of 192 (fakes arm) and 138 of 192 (both arm).
  - Mean |change| is 9.1, 9.6 and 5.7 points respectively.
  - The fakes-arm Spearman correlation with JPEG dose is ±1.00 for 15 of 24 detectors.
- **The direction depends on the detector.**
  - Our CLIP models and UnivFD-linear (under downscale) treat degradation as evidence of "fake". Degrading only the fakes *raises* their AUROC (e.g. B16 A2 12ep: +9.1 at JPEG 75, +9.8 at factor 0.33). Degrading only the reals lowers it (−17.3, −19.5).
  - Most DeepfakeBench CNNs, Xception and SBI treat JPEG compression as evidence of "real". At JPEG 40 the fakes arm drops by 15–30 points (e.g. RECCE −29.8, Xception −24.2) and the reals arm rises.
  - Under strong downscaling (0.33), many CNNs flip to treating blur as "fake".
  - UnivFD-linear has the largest response: −50.5 points (fakes arm, JPEG 60).
- **The symmetric arm is not ≈ base.**
  - Degrading both classes lowers AUROC by 1–11 points at the strongest doses, e.g. Effort −9.4 (JPEG 40) and −11.0 (factor 0.33).
  - By the audit's criterion, every detector is also **quality-sensitive**, not only shortcut-using.
  - The asymmetric response ((fakes − reals)/2) is still larger than |both| for most CNNs under JPEG, e.g. RECCE −22.2 vs −8.2, Xception −17.7 vs −6.6.

### 4.3 Limitations

- Degradation is applied to the 224 crop, not to the source video before detection, so it is not identical to a dataset whose fakes were stored at lower quality.
- With four sets, the across-set mean has a wide interval; read the per-set CIs.
- UnivFD-linear's JPEG response changes sign between Q95 and Q85. That is reported as measured, and its cause is not investigated.

### 4.4 What it means

The paper's injection experiment measured one asymmetric arm. E3 shows that this arm combines two things:
- **sensitivity to class-asymmetric quality**, a shortcut-like response whose sign is detector-specific;
- **a general quality sensitivity**, the "both" arm.

A causal statement must report all three arms and must not assume one direction for all detectors.

## 5. E4: border-masked and face-only detector evaluation

**Scripts:** `scripts/93_view_eval.py`, `scripts/94_e4_run.sh`. **Tables:** `outputs/tables/phase4/e4_views.{md,csv}`. **Visual check:** `outputs/phase4/e4/views_check.png`.

### 5.1 Design

**Views**, applied at evaluation time through the eval-only hook `SANECLIP_EVAL_VIEW`, off by default:
- **border_const:** the band outside the face box is replaced by the CLIP mean colour.
- **center:** the band is cropped away and the face resized back to 224 bicubic.

**Band width:** 0.115 of the crop side. This is the part of the 1.3× margin crop outside the face box. The audit suggested 20%, but the visual check showed 20% cuts into the face, so the band was narrowed. Configurable with `SANECLIP_EVAL_BAND`.

**Detectors and baseline:** all 24 detectors, on a pool of the 30 test sets (62,547 unique crops). The "full" baseline is each detector's existing prediction on the same crops.

### 5.2 Deviation from the plan, and two fixes

- **Pool sampling.** The pool was meant to take ≤ 4 frames per video for video sets. The eval manifests leave `video_id` empty for video sets, so every set was sampled as an image set: ≤ 500 frames per class, drawn at random. Re-scoring every detector under both views would take hours, so the pool was kept and the table header states it.
- **Comparison bugs, fixed (no score changed).**
  - The first `compare` run grouped the view scores by the empty `video_id` and returned NaN for the 20 video sets.
  - The second run filled the gap with `source_video_id`. For a *fake* video that column names the real video it was made from, so a fake and its source real fell into one group, and video AUROC on those groups is meaningless. DFDC was hit hardest (814 of 815 groups mixed both labels), which produced the apparent −20-point "DFDC outlier" in all 24 detectors. DFD (358 mixed groups), DeepSpeak (149) and DFDCP (41) were partly affected.
  - `compare` now takes each frame's video ID from the detector's own full-crop predictions, so the views and the baseline use identical frames and identical grouping. All 720 detector × set cells have values. The numbers below are from this third run.

### 5.3 Results (AUROC points, view − full)

- **Mean over 24 detectors × 30 sets:**
  - border_const −2.9 (clean sets −1.7, leaky −3.2);
  - center −1.0 (clean −0.5, leaky −1.2).
  - Across sets, the border-view change ranges from −8.3 (df40_facedancer) to +0.5; there is no outlier. DFDC is −2.4 (border) and −1.9 (centre).
- **Set level, all detectors pooled:** the border-view change correlates weakly and not significantly with the border probe, Spearman −0.29 (p = 0.12). The centre view shows nothing (−0.03). The two views agree only moderately on which sets lose (correlation 0.48).
- **The detectors split into two groups** (correlation of a detector's border-view change with the border probe over 30 sets; a shortcut predicts a *negative* value, larger losses where the border leaks more):
  - **FF++-trained CNNs (DeepfakeBench and Xception, 13 detectors):** the mean of their changes correlates −0.53 with the border probe (Spearman, p = 0.003). Individually it is significant at p < 0.01 for Xception (−0.69), Capsule (−0.66), SPSL (−0.53), RECCE (−0.53), SRM (−0.49) and EfficientNet-B4 (−0.49). Xception, Capsule and RECCE also pass a Bonferroni threshold over 24 tests (p ≤ 0.002). The exceptions are CNN-Aug (+0.33), Meso4 (+0.27) and Meso4-Inception (+0.08), the weakest detectors (full AUROC 0.54–0.61).
  - **CLIP-based detectors, SBI and Forensics Adapter (11 detectors):** no shortcut pattern; the mean correlates +0.27 (p = 0.14). Forensics Adapter (+0.55, p = 0.002) and SBI (+0.53, p = 0.003) show the reverse: they lose *less* where the border leaks more. Our six CLIP models lie between −0.14 and +0.33.
- **Size of the drop:** our CLIP models lose the most on border masking on average (−4.4 to −5.9 points) but uniformly across sets, i.e. they use context in general, not leaking context in particular.

### 5.4 Limitations

- Masking removes real information too (blending seams near the face edge). A drop does not by itself prove shortcut use, and a missing correlation does not prove its absence.
- The views are out-of-distribution for every detector, and the drop includes that shift.
- The 30 sets are not independent (several share their reals), so the per-detector p-values are optimistic; the sign pattern across the 13 CNNs is the more robust evidence.
- The pool is random frames, not ≤ 4 per video (§5.2).

### 5.5 What it means

The audit asked for direct, probe-independent evidence. E4 gives it, and the answer depends on the detector family:
- **FF++-trained CNNs show a shortcut-like pattern.** They lose more from masking the border in sets where the border leaks more. This supports the shortcut claim for these detectors specifically.
- **CLIP-based detectors, SBI and Forensics Adapter do not.** Our CLIP models rely on context, but equally in clean and leaky sets.
- The paper should therefore not state the shortcut as a property of all detectors.

## 6. E5: separability within method families

**Script:** `scripts/97_within_family.py`. **Table:** `outputs/tables/phase4/e5_within_family.{md,csv}`.

### 6.1 Design

The model: slope of logit(video AUROC) per +0.1 of leak, fitted by OLS over the sets of one family, per detector.
- **Celeb-DF++ only:** CIs from an identity bootstrap, and from identity plus generator resampling (B = 1000).
- **All sets of a family:** set bootstrap (B = 2000) and LOCO.
- **Interaction:** each detector's deviation from the mean slope.

### 6.2 Results (leak v2; leak v1 gives the same pattern)

| family | sets | mean slope | CI | detectors whose deviation excludes 0 |
|---|---|---|---|---|
| Celeb-DF++ face-swap | 7 | +0.114 | id [−0.146, +0.386]; +gen [−0.978, +0.803] | 1 / 0 of 24 |
| Celeb-DF++ reenactment | 14 | +0.405 | id [+0.324, +0.513]; +gen [+0.215, +0.816] | 13 / 6 of 24 |
| all face-swap | 18 (5 clusters) | −0.061 | set [−0.218, +0.069]; LOCO −0.074 to −0.021 | 9 of 24 |
| all reenactment | 20 (2 clusters) | +0.336 | set [+0.151, +0.616] | 4 of 24 |

### 6.3 Limitations

- Within a family, leak can still track generator quality: a worse generator may both leak more and be easier to detect.
- The pooled reenactment estimate has only 2 clusters.
- The Celeb-DF++ face-swap leak range is narrow (0.54–0.71), which limits power there.

### 6.4 What it means

The separability effect is not purely a family confound: it holds inside reenactment with the reals fixed. E1 shows that in exactly those sets, the leak is largely construction, i.e. storage format and bitrate. The two together say that detectors score higher where the *construction* differs more. Whether they use that difference is what E3 and E4 test, and their answer is mixed: there is quality sensitivity (E3), and border use that tracks the leak only in the FF++-trained CNNs (E4).

## 7. E6: reconstruction negatives from two autoencoder families, crossed

**Scripts:** `scripts/99_recon_crossed.py`, `scripts/100_e6_run.sh`. **Table:** `outputs/tables/phase4/e6_recon_crossed.{md,csv}` (per seed in the CSV). **Visual check:** `outputs/phase4/e6_check.png`.

### 7.1 Design

**Second autoencoder:** the VQ-f4 autoencoder of `CompVis/ldm-celebahq-256` (a non-SD family).

**Check of the existing negatives:** the local SD-1.5 VAE (`sd-vae-ft-mse`) reproduces the stored training negatives (mean |diff| 0.007), confirming they are SD-1.5 reconstructions. Reconstruction PSNR: SD-1.5 35.2 dB, VQ 37.5 dB.

**Training:**
- A2vq was trained with the paper's pilot config (`outputs/E3_pilot/A2`: ViT-B/16, 12 epochs), 3 seeds.
- The only change: the 21,507 reconstruction negatives are VQ reconstructions of the same frames (`data/manifests/train_val_vq.csv`).
- Compared with the existing A1 (no reconstruction) and A2 (SD-1.5 negatives), 3 seeds each.

**Crossed test sets:** 6,000 FFHQ aligned reals vs their reconstruction by each autoencoder at 224, i.e. recon_sd15, recon_vq, and recon_sdxl (= the paper's `aligned_224`). Also the DF40 synthesis and editing groups and the four clean face-swap sets.

### 7.2 Results (AUROC, mean over 3 seeds [min, max])

| training negatives | recon_sd15 | recon_sdxl | recon_vq | synthesis | editing | face-swap clean 4 |
|---|---|---|---|---|---|---|
| A1 (none) | 0.595 [0.591, 0.597] | 0.620 [0.613, 0.628] | 0.710 [0.690, 0.728] | 0.709 [0.701, 0.717] | 0.774 [0.738, 0.808] | 0.851 [0.847, 0.854] |
| A2 SD-1.5 | 0.665 [0.630, 0.695] | 0.563 [0.489, 0.600] | 0.777 [0.757, 0.793] | 0.735 [0.723, 0.744] | 0.891 [0.862, 0.911] | 0.836 [0.833, 0.839] |
| A2 VQ | 0.546 [0.522, 0.558] | 0.600 [0.585, 0.610] | 0.903 [0.897, 0.914] | 0.747 [0.744, 0.754] | 0.832 [0.827, 0.837] | 0.841 [0.836, 0.848] |

- **Matched autoencoder:** each A2 gains most on reconstructions by its own autoencoder (+7.0 SD-1.5, +19.3 VQ).
- **Other autoencoders:** each loses on the SD family's other members: SD-1.5-trained loses −5.7 on SDXL; VQ-trained loses −4.9 on SD-1.5 and −2.0 on SDXL. The SD-1.5-trained model gains +6.6 on VQ, but its seed ranges overlap A1's only narrowly, and it does not transfer to SDXL.
- **DF40 synthesis and editing:** both A2 variants gain (+2.6/+3.8 and +11.7/+5.8). Seed spread is large on single sets, e.g. MidJourney 0.43–0.82 across A2 VQ seeds and 0.39–0.49 across A1 seeds.
- **Clean face-swaps:** both lose about 1–1.5 points, beyond A1's seed range (0.847–0.854).

### 7.3 Limitations

- Pilot scale only (B/16, 12 epochs), as in the paper's ablation. The 90-epoch L/14 model was not retrained.
- Seeds are not paired across variants, so the A1 seed spread is the noise floor (about ±0.5–3.5 points depending on the set).
- The two autoencoders differ in reconstruction quality (35.2 vs 37.5 dB), which is not controlled.
- One non-SD family only.

### 7.4 What it means

The reconstruction-negative gain is largely specific to the decoder used for training. It does not reach SDXL from SD-1.5, the transfer the paper's aligned_224 test implicitly assumes. The audit's condition applies: "reconstruction negatives improve generalisation" cannot stay in the paper as stated. A scoped statement is supported at pilot scale: reconstruction negatives (of either family) raise AUROC on DF40 editing and synthesis sets and cost about 1 point on clean face-swaps.

## 8. Files

| experiment | code | outputs |
|---|---|---|
| E1 | `scripts/92_real_control.py` | `outputs/tables/phase4/e1_real_control.{md,csv}`, `outputs/phase4/e1/`, `data/processed_phase4/e1/`, log `outputs/phase4_e1.log` |
| E2 | `scripts/98_source_heldout.py` | `outputs/tables/phase4/e2_matched_identity.{md,csv}`, `e2_matched_auroc.csv`, `outputs/phase4/e2_matched/` |
| E3 | `scripts/95_dose_response.py`, `scripts/96_e3_run.sh`; hook `SANECLIP_EVAL_DEGRADE` in `src/saneclip/data/dataset.py` | `outputs/tables/phase4/e3_dose.{md,csv}`, `outputs/phase4/e3/`, log `outputs/phase4_e3.log` |
| E4 | `scripts/93_view_eval.py` (compare fixed, §5.2), `scripts/94_e4_run.sh`; hooks `SANECLIP_EVAL_VIEW`, `SANECLIP_EVAL_BAND` | `outputs/tables/phase4/e4_views.{md,csv}`, `outputs/phase4/e4/`, logs `outputs/phase4_e4.log`, `outputs/phase4_e4_compare.log` |
| E5 | `scripts/97_within_family.py` | `outputs/tables/phase4/e5_within_family.{md,csv}` |
| E6 | `scripts/99_recon_crossed.py`, `scripts/100_e6_run.sh` | `outputs/tables/phase4/e6_recon_crossed.{md,csv}`, `outputs/E6/A2vq/seed{0,1,2}/`, `data/manifests/train_val_vq.csv`, `data/manifests/eval_aligned_224_{sd15,vq}.csv`, logs `outputs/phase4_e6_make.log`, `outputs/phase4_e6.log` |

The eval hooks in `dataset.py` are read only when `train` is false and the environment variable is set. Without the variables, training and evaluation behave exactly as before.

## 9. Open items

1. **E1 statistics:** compute CI and point estimate on the same statistic (see §2.3).
2. **E1 DF40:** a faithful control needs the original DF40 images; the current Part I is an approximation.
3. **E4 DFDC:** resolved. The −20-point outlier was a grouping bug in `compare` (fakes grouped with their source reals), fixed in §5.2.
4. **E4 pool:** if a ≤ 4-frames-per-video pool is wanted, rebuild the pool grouping frames by the eval predictions' video ID (not `source_video_id`, which names a fake's source real) and re-score. That is several hours of GPU time.
5. **E6:** a second non-SD autoencoder and the 90-epoch L/14 scale are not done.
6. **Carried over from Phase 3:**
   - B ≥ 10,000 for the head-to-head comparisons;
   - GenD's DFDC split;
   - identity labels for WildDeepfake and DeepSpeak;
   - balance-based matching;
   - fully official crops for the external detectors (needs the dlib/RetinaFace downloads, which are not approved).
