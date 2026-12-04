# Audit of `paper/draft_v4.html` / `draft_v4.md`

Audit date: 2026-12-03. Scope: the manuscript (HTML and MD have the same text), every table in `outputs/tables/`, the raw probe file `outputs/E1_source_only/leak_probes.csv`, the evaluation manifests in `data/manifests/`, and the scripts `47_leak_probes.py`, `52_full_audit.py`, `56_head_to_head.py`, `60_ffpp_identity_effect.py`, `61_leak_matched_eval.py`, `62_cluster_bootstrap.py`, `64_celebdfpp_analysis.py`, `src/saneclip/metrics.py`, and `docs/MASTER_PIPELINE.md`.

How to read the tags:
- **[VERIFIED]**: confirmed by recomputing from the repository files, or by reading the code that produced the number.
- **[SUPPORTED]**: a methodological weakness that the files show, but whose size has not been measured.
- **[UNVERIFIED]**: needs files or experiments that are not in the repository.

No number in the manuscript was changed or reconciled during this audit. Where two numbers conflict, the audit says which file each one comes from.

---

## A. Overall assessment

**Research quality.** The research question is relevant and the infrastructure is unusually complete: per-set probes, matched variants, a one-class intervention, 24 detectors, three seeds for the main models, and a script for almost every number. The negative results (erasure is not the cause; reconstruction negatives hurt face-swap and reenactment) are valuable and should be kept.

**Technical reliability.** Not yet reliable enough to submit. Four problems go to the core of the paper:
1. The main quantity, "leak", mixes construction leakage with genuine generator evidence, so it does not measure what the title says (C5).
2. The clean/leaky split that almost every result depends on is unstable. It flips under a second run of the same probe, and it is fully confounded with manipulation family: all six clean sets are face-swap sets (C4).
3. The cluster bootstrap that replaced the set bootstrap is not valid with this cluster structure. Several of its intervals are just the minimum and maximum of two numbers (C3).
4. The paper's own leak-controlled re-evaluation (Section 5.7) finds that the measured cues do *not* explain detector differences. The abstract, title and conclusion still present the differences as caused by leakage (C6).

**Novelty.** Plausible, but not yet shown. The related-work paragraph has an open TO-DO, the closest competitor (Pagon et al.) has not been read in full, and there is no reference list.

**Submission readiness.** About two to three revision cycles away. Most fixes are recomputation and rewording. A small number of targeted experiments (Section E) are needed for the central claim.

---

## B. Complete list of identified problems

Severity: **Critical** = threatens validity; **Major** = substantially weakens evidence; **Moderate** = needs methodological or interpretive improvement; **Minor** = presentation.

### Critical

#### C1. The abstract and Section 5.3 report different CIs for the same statistic [VERIFIED]
- **Location:** Abstract result (1) and (2); Table 3; Section 10.
- **Evidence:** `outputs/tables/cluster_bootstrap.md` §1 lists both intervals side by side:

  | detectors | estimate | set-level CI ("old") | cluster CI ("new") |
  |---|---|---|---|
  | all 24 | 0.83 | [0.74, 0.89] | [0.40, 0.87] |
  | 9 strongest | 0.27 | [0.03, 0.63] | [-0.18, 0.57] |

  The abstract quotes the *old* set-level intervals, which `full_audit.md` §2 produced (2,000 resamples of sets). Section 5.3 quotes the *new* cluster intervals. The header "all statistics are recomputed" is therefore false for the abstract.
- **Why it matters:** The two intervals answer different questions. They lead to opposite conclusions for the nine strongest detectors: the old interval excludes 0, the new one does not. A reviewer will see this at once.
- **Impact:** Credibility. The abstract claims more certainty than the body.
- **Correction:** Choose one inference method for the whole paper (see C3, because neither current method is adequate). Quote only that method everywhere and state it in the table captions.
- **Work:** Recalculation.

#### C2. Section 5.5 text and Table 6 use different bootstrap methods for the same pairs [VERIFIED]
- **Evidence:**

  | pair | Section 5.5 text (cluster, `cluster_bootstrap.md` §3) | Table 6 (set-level, `head_to_head.md`) |
  |---|---|---|
  | Forensics Adapter vs UnivFD linear | +19.2 [+15.4, +31.5] | +19.2 [+14.5, +23.8] |
  | Effort vs Forensics Adapter | -10.1 [-16.8, -5.7] | -10.1 [-14.0, -6.4] |
  | SBI vs DFB-SRM | +10.4 [+4.8, +21.3] | +10.4 [+2.3, +18.9] |
  | L14 A1 vs A2 | +2.8 [+0.6, +12.2] | +2.8 [+0.2, +5.7] |

  Neither number is a typo; each faithfully copies its file. The Table 6 caption does not say which method it uses.
- **Correction:** Same as C1: one method throughout, and a caption that names it.
- **Work:** Recalculation and editing.

#### C3. The cluster bootstrap as implemented does not give valid intervals [VERIFIED from code and output]
- **Location:** `scripts/62_cluster_bootstrap.py`; every "cluster CI" in Tables 3 and 4, Section 5.5, Section 5.7 and the abstract.
- **Evidence:**
  1. **Clusters are very unequal.** There are 11 clusters, and one (`celebdf_pool`) holds 19 of the 30 sets (63%), with both clean (Celeb-DF, FSGAN) and leaky sets in it. Whether a draw contains that cluster ((10/11)^11 ≈ 35% of draws do not) decides most of the result. This explains why point estimates sit at the edge of their intervals: 0.83 in [0.40, **0.87**], and +19.2 in [**+15.4**, +31.5].
  2. **Family intervals collapse to the minimum and maximum of two numbers.**
     - Reenactment: 5 sets are in `celebdf_pool` (mean -1.1) and HeyGen is its own cluster (-2.5). The "CI" [-2.5, -1.1] is just these two values, even though the sets inside range from -7.7 to +12.8.
     - Wild: [-2.0, -1.7] is just WildDeepfake (-2.0) and DeepSpeak (-1.7).
     - Editing: [+2.1, +14.5] is e4e (+2.1) and the mean of CollabDiff and StyleCLIP (+14.45).
     - Therefore "face-swap -0.7 [-1.4, -0.5]" and "reenactment -1.3 [-2.5, -1.1]" do **not** show significant negative effects. They are artifacts of having 2 to 5 clusters.
  3. **Only some uncertainty is included.** AUROC values are treated as fixed, with no resampling of videos inside sets, and draws with no clean set are discarded. Test-sample noise is left out, which is large for sets with 40 to 93 videos per class (M4).
  4. **Percentile intervals from 11 very unequal clusters** are known to undercover. The standard few-cluster corrections (wild cluster bootstrap, CR2 small-sample correction) are not used.
- **Why it matters:** Every "excludes 0" statement in Sections 5.3 to 5.7, and the abstract's family effects, rest on these intervals.
- **Correction:**
  - Use a **two-stage (hierarchical) bootstrap**: resample clusters, then resample videos inside each selected set, and recompute AUROC from the per-video predictions.
  - For regressions, use **cluster-robust CR2 standard errors with Satterthwaite degrees of freedom**, or a **wild cluster bootstrap (Rademacher or Webb weights)**.
  - Add **leave-one-cluster-out (LOCO)** estimates as a sensitivity table.
  - For any group with fewer than about 5 clusters (editing, reenactment, wild), **do not report an interval at all**. Report per-set values and per-seed signs instead.
- **Work:** New analysis script. The per-video prediction files are needed (`outputs/E0/*/eval/preds_*.csv` exist for most detectors; UnivFD linear and kNN have none, per Section 5.7).

#### C4. The clean/leaky split is unstable, chosen after seeing results, and confounded with family [VERIFIED]
- **Evidence:**
  - **Knife-edge values.** Two of the six "clean" sets are just under the 0.70 cut: DeepFaceLab 0.6944 and FSGAN 0.6851 (`leak_probes.csv`). No leak value has a CI.
  - **The split flips on a second run.** `61_leak_matched_eval.py` reruns the same feature probe on a different sample (`matched_eval_leak.csv`, column `leak_all_before`). It gives DFDCP **0.759** (Table 1: 0.50), DeepFaceLab **0.769** (0.69), Celeb-DF 0.615 (0.48), DFDC 0.52 (0.64), and InSwapper **0.691** (0.74). Under that run DFDCP and DeepFaceLab are leaky and InSwapper is clean. Section 5.7's "5 originally clean" sets come from this second definition, not from Table 1's six.
  - **Family confound.** All 6 clean sets are face-swap sets. The leaky group holds all 8 synthesis, 3 editing, 6 reenactment and 2 in-the-wild sets, plus 5 face-swap sets. So "clean vs leaky" cannot be separated from "old face-swap vs everything else".
  - **Fragile rank result.** Dropping any one of the 6 clean sets moves the 9-strongest Spearman between **0.13 and 0.27** (recomputed).
  - **Post-hoc cut.** The 0.7 cut was chosen after seeing results (Section 9 admits this).
- **Why it matters:** Tables 3, 4 and 6, Section 5.5, and the clean -0.7 vs leaky +2.2 statement all depend on this binary split.
- **Correction:**
  - Treat leak as a **continuous covariate measured with error**. Estimate it with repeated-split or bootstrap probe AUROC and report a CI per set.
  - Show results over a range of cuts and as a continuous model.
  - Always control for family, for example with set-family fixed effects or within-family analyses only.
  - State explicitly that the leak contrast and the family contrast cannot be separated with the current sets.
- **Work:** Recomputing the probes with uncertainty (cheap) and reanalysis.

#### C5. The "leak" score measures low-level separability, not construction leakage [SUPPORTED]
- **Location:** Title, Abstract, Sections 4, 5.4, 8 and 10.
- **Evidence:**
  - **For whole-image fakes, every pixel is fake.** In synthesis (DiT, SiT, StyleGAN, SD, PixArt, MidJourney), editing (e4e, StyleCLIP, CollabDiff) and full-frame reenactment (FOMM, TPSM, LIA, the talking-head models), the generator produces every pixel, including the border. Frequency and sharpness differences there are the generator's own traces. Upsampling and spectral artifacts of generators are the classic signal that genuine detectors rely on. They are not dataset-assembly artifacts.
  - **The border probe does see part of the face.** It masks only the central 60% × 60% of a 224 × 224 face crop (`47_leak_probes.py`: `b = int(0.2*h)`). The outer 20% band of an aligned face crop contains forehead, hair, jaw, ears and cheeks. "Never sees the face" is false. At best it "never sees the central face region".
  - **What the evidence does show.** It cleanly demonstrates construction leakage only where the generator is held constant and the construction differs. Examples: native-size mismatch (178 × 218 reals vs 1,024 px fakes), the Celeb-DF++ contrast (same reals, fakes re-rendered at another resolution), and the one-class injection.
- **Three different things the paper currently calls one name:**
  1. **Class-predictive nuisance information:** any low-level statistic that predicts the label in a given set, whatever its origin. This is what Table 1 measures.
  2. **Dataset-construction leakage:** label-predictive information that comes from *how the set was assembled*, such as different real source, resolution, codec, crop pipeline or storage format. It would disappear if both classes went through the same pipeline from the same source.
  3. **Genuine manipulation information:** traces the manipulation itself leaves, such as blending boundaries, generator spectra and temporal artifacts. A detector *should* use this.
- **Correction:**
  - Rename the measured quantity to "low-level separability" or "source-only separability".
  - Call it leakage only where there is a construction contrast: matched-generator comparisons, native-size mismatch, or a different real source with the same fake pipeline.
  - Change the title. "Source Leakage in 30 Test Sets" is not supported.
  - Remove "24 of 30 sets leak" from the abstract, or restate it as "24 of 30 sets are separable at AUROC ≥ 0.70 by low-level statistics alone".
- **Work:** Mostly rewriting. Experiments E1 and E2 (Section E) would turn part of this into real leakage evidence.

#### C6. The paper's own leak-controlled re-evaluation contradicts its causal framing [VERIFIED]
- **Evidence:**
  - Section 5.7 reports that after propensity matching, detector AUROC changes by at most 1.6 points, and that head-to-head differences on the leaky sets do not move (Forensics Adapter − Effort: -5.6 before and after). Its own interpretation: "the measured low-level cues do not explain the clean-versus-leaky differences".
  - Yet the abstract says detectors "gain on leakier sets", result (5) "shows the dependence causally", and the conclusion says "much of the real-vs-fake signal sits in how the set was assembled".
  - The injection (Section 5.6) shows that detectors **can be moved** by an artificial, extreme (JPEG Q40), one-class degradation. It does not show that AUROC on the *natural* leaky sets is driven by such cues. Section 5.7 is the more direct test of that, and it says no.
- **Correction:**
  - Restructure the narrative around three findings:
    - (a) Many sets are separable by low-level statistics.
    - (b) Detectors are sensitive, in family-specific directions, to induced one-class compression.
    - (c) On natural sets, controlling the measured cues does not change detector rankings or pairwise gaps, so the observed rank differences are better explained by set family or generator than by the measured cues.
  - Remove "causally" from the abstract except for the narrow injection statement.
- **Work:** Rewriting.

#### C7. The persistent leak in e4e, FOMM, TPSM and UniFace is attributed to "different real populations", but these sets use the same real images as the clean FSGAN set [VERIFIED]
- **Location:** Section 5.2 ("not the leak from different real populations (e4e ..., FOMM ..., TPSM ..., UniFace ...)").
- **Evidence:** The manifests show that DF40 e4e, FOMM, TPSM, UniFace, FSGAN and 13 others share the **byte-identical set of 2,000 real crops** (`data/processed/df40/_real_cdf/...`). FSGAN (0.69, "clean") uses the same reals as FOMM (0.96).
- *Phase 1 provenance check (`src/saneclip/provenance.py`):* The fake file names show that the fakes also come from Celeb-DF:
  - e4e fakes are named `Celeb-real_inversions__NNNNN` (inversions of Celeb-DF real frames);
  - FOMM, TPSM and UniFace fakes are named `id<target>_id<source>_<video>` with Celeb-DF identities;
  - the DiT, SiT, StyleGAN and PixArt fakes are named `Fake_from_Celeb-real_id<N>_<video>` or `Fake_from_Youtube-real_<N>`.

  So for these sets neither the real nor the fake population differs. The paper's explanation is wrong for them.
- **Explanation:** The real side is identical across these sets, so the difference in separability comes from the fake side: generator output, fake-side processing, or which source videos or images the fakes were made from. If "different real populations" was meant as "the fakes were generated from a different source population than the provided reals" (plausible for e4e, editing CelebA-HQ/FFHQ images), the manuscript must say so and document it. For FOMM, TPSM and UniFace, DF40's own documentation of source videos must be checked.
- **Correction:** Rewrite the sentence. Add the provenance table (Section D, phase 2).
- **Work:** Checking DF40's metadata, then editing.

### Major

#### M1. Dataset count: 30 vs 32 rows; FaceShifter [VERIFIED]
- Table 1 has 32 rows: the 30 evaluation sets plus FF++ test and FF++ FaceShifter. `full_audit.md` and every statistic use exactly the 30 non-FF++ sets.
- FaceShifter (0.67) is below 0.70 but is not in the abstract's list of six because it is not one of the 30.
- **Correction:** Split Table 1 into "in-domain references (FF++ test, FaceShifter; not counted)" and "30 cross-dataset test sets". Say this in the caption.

#### M2. Number of independent real-image sources: 11 vs "at most 13" [VERIFIED]
- `62_cluster_bootstrap.py` defines 11 clusters. Section 9's "at most 13" has no source in the repository.
- The 11 also include an **assumption**: CollabDiff and StyleCLIP are merged into `celeba_like` because both have 178 × 218 reals, but their real files differ (1,000 vs 1,000 different paths). Whether they are the same CelebA images is not checked.
- Other dependencies are not modelled: Celeb-DF++ reals are Celeb-DF reals (the paper says so); DFDCP and DFDC come from the same production effort; the 18 shared DF40 fake sets are probably generated from overlapping Celeb-DF source videos. Real-source clustering alone understates dependence.
- **Correction:** Use one number (11, or whatever the provenance table supports), with the clustering rule stated and justified. Consider two-way clustering (real source × fake source pipeline).

#### M3. Frame-level vs video-level evaluation, and correlated frames treated as independent [VERIFIED]
- **Inconsistent level.** Section 3 defines the metric as video-level AUROC. Section 5.7 (matching) and Section 5.8 (Celeb-DF++) use **frame-level** AUROC. The two are not comparable.
- **The same real images get different video IDs in different sets.** The shared 2,000 Celeb-DF real crops carry **814 video IDs** in the swap and reenactment manifests but **2,000 IDs** (one per frame) in DiT, SiT, StyleGAN3, StyleGAN-XL, PixArt, SD 2.1 and e4e. Consequences:
  - (a) In those 7 sets the leak probe's `GroupKFold` puts frames of the same Celeb-DF video into training and test folds. The probe can match on video-specific background, which inflates their leak values.
  - (b) Their "video-level" AUROC treats correlated frames as independent videos.
  - (c) Bootstrap CIs over "videos" on those sets are too narrow.
- **Correction:** Assign real crops their true source-video ID in every manifest. Group probe CV and bootstraps by source video (or identity). Report video-level AUROC everywhere, with frame-level results in an appendix if needed.

#### M4. No uncertainty is reported for any per-set number [VERIFIED]
- Small sets:
  - DeepFaceLab: 49 real / 99 fake videos.
  - HeyGen: 50 / 51 videos.
  - WildDeepfake: 93 / 81 videos.
  - Celeb-DF++: about 40 fake videos per generator.
  - Celeb-DF: 176 real videos.
- `08_evaluate_all.py` already computes video-bootstrap CIs, but no table reports them. Single-set changes such as "-35 points" and "TPSM +12.8" have no interval.
- **Correction:** Add video-bootstrap CIs to Table 1 (probe AUROC), the per-set AUROC matrix (appendix), Table 5 and the counterfactual changes. Use DeLong's test for paired AUROC comparisons on the same set.

#### M5. Multiple comparisons are not corrected [VERIFIED]
- There are 36 pairwise head-to-heads, 23 interactions, 24 × 2 intervention responses, 5 leak cuts, 5 families, and several matched variants, all with "excludes 0" language.
- Several intervals only just exclude 0: B16 A2 +0.91 [+0.04, ...], B16 A2f [+0.07, ...], L14 A1 vs A2 [+0.2, +5.7].
- **Correction:**
  - Pre-specify a small confirmatory set (for example: the overall clean-vs-leaky agreement, the four Table 6 pairs, and A2 − A1 by family) and apply **Holm** to it, since it controls family-wise error and is valid under dependence.
  - Treat the rest as exploratory and apply **Benjamini–Hochberg** FDR. Use Benjamini–Yekutieli if the dependence is arbitrary, which it is here because all tests share sets.
  - Report adjusted p-values or simultaneous intervals.

#### M6. The "9 strongest detectors" analysis is biased by how the group was chosen and by near-duplicate variants [VERIFIED]
- **Chosen on the outcome.** The nine are selected by mean AUROC over all 30 sets, which includes the leaky sets being compared. Narrowing the range of detectors lowers rank correlation mechanically.
- **Six of the nine are the authors' own variants**, separated by about one point of seed noise. Ranking near-ties gives near-random ranks.
- **Inconsistent definitions.** Section 5.5 calls its nine-detector pool "independent strong detectors", but it contains L14 A1 and A2 (the same recipe), B16 A1, and SBI (mean 0.678, rank 15 of 24). Section 5.8 defines "the 9 strongest" by clean-set mean, a third definition.
- **Correction:** Use **only independent detectors** (one per family, for example the best seed-averaged variant of ours plus the externals), selected on a criterion that does not use the test sets, such as FF++ validation AUROC. Report the Spearman's sensitivity to ties, and say that n < 10 detectors cannot support a statement about rank stability.

#### M7. The leak-dependence regression (Table 4) is misspecified for inference [SUPPORTED]
- **Leak is measured with error,** so the interactions are attenuated or biased (errors in variables). Leak is also confounded with family (C4).
- **AUROC is bounded,** so a linear model near 0.5 and 1.0 is distorted. Use logit(AUROC), or a probit-scale d′.
- **The reference detector (L14 A1) is arbitrary.** Report detector-specific slopes with a sum-to-zero constraint instead.
- **Within-set sampling variance is ignored.**
- **Correction:** Fit a mixed model: logit(AUC_ds) = α_d + β_s + γ_d·leak_s + ε_ds, with ε_ds weighted by the inverse bootstrap variance. Add family × detector terms. Use CR2 / wild-cluster inference by source cluster. Add a sensitivity analysis that uses the repeated-probe leak estimates (SIMEX, or regression calibration).

#### M8. Counterfactual (Section 5.2, Table 2): diluted summary and stale source [VERIFIED]
- **The pair-min variant changes almost nothing.** It is **byte-identical in its probe features to the original for 17 of 24 sets** (all `df40p_*` probe values equal `df40_*` for DiT, SiT, StyleGAN3, StyleGAN-XL, DeepFaceLab, SadTalker, SimSwap, WhichFaceIsReal, BlendFace, FaceDancer, FSGAN, InSwapper, UniFace, FOMM, LIA, TPSM and Wav2Lip, because real and fake are already 256 × 256). "Kendall τ 0.97, 0.5 points mean change" is therefore mostly 17 unchanged sets. Recompute over the 7 sets that changed.
- *Phase 1 check (`scripts/74_counterfactual_v2.py`):* pixel comparison confirms that 17 of 24 pair-min sets are identical to the originals. On the 7 changed sets, Kendall τ is 0.93 and the mean |change| is 1.7 points (paper: 0.97 and 0.5). The full 21 × 24 matrix has a second -34 change that the paper misses: SBI on StyleGAN3, -34.3 (pair-min + JPEG).
- **The largest-change claims come from a smaller analysis.** The "largest single-set changes" (-35, -25, -23, -22) come from `counterfactual.md`, which covers only 9 detectors × 12 DF40 sets, not Table 2's 21 × 24. The largest change across 21 × 24 has not been checked. Also, UnivFD linear on CollabDiff (-22.8) ties L14 A2 on CollabDiff, so the ranking of "largest" is unstable.
- **Mixed feature groups in one list.** HeyGen and StyleCLIP are quoted with the frequency group, SiT and StyleGAN3 with "all". Use one.
- **Matching native size and adding JPEG Q75 does not equalise processing history.** Celeb-DF reals were H.264-coded video frames; DF40 fakes are often PNG output of a generator. The same JPEG then gives single compression on one class and double compression on the other.
- **Correction:** Regenerate the "largest changes" from the full 21 × 24 matrix. Report Table 2 only on changed sets. Describe matching as "removes native-size differences and adds a common JPEG" (Section 7 discusses further controls).

#### M9. Intervention (Section 5.6): several factual errors [VERIFIED]
1. **The wrong probe is quoted.** "The face-free probe rises from 0.49–0.59 to 0.996–1.0" quotes the **all-feature** probe (`inj_*` rows, column `all`). The border-only (face-free) probe rises only to **0.57–0.81 on Celeb-DF** and **0.70–0.94 on DFD**.
2. **Only two of the four sets were probed.** Probes exist only for Celeb-DF and DFD. DFDCP and DFDC were not probed after injection.
3. **The video counts are wrong.** "300 real and 300 fake videos" is false for Celeb-DF (**176** real videos) and DFDCP (**230**). See `eval_inj_*_base.csv`.
4. **The base range covers two sets.** "Base source-only AUROC 0.49 to 0.59" covers only those two sets. DFDC is 0.64 (Table 1).
5. **The abstract mixes metrics.** "Shifts AUROC by 5 points or more for 17 of the 24 detectors and by up to 31 points": both numbers are the *response* = (fake_x − real_x)/2, not AUROC shifts. The largest actual shift is **-42.1** (UnivFD linear, fake_jpeg). L14 A1 moves 5.0 points on real_jpeg but is not among the 17.
6. **Small effects are counted without uncertainty.** "16 detectors read compression as a cue for real" counts every negative response, including Effort -4.1, CNN-Aug -4.1 and UnivFD kNN -3.6. There are no CIs.
7. **The design is narrow.** There is a single quality level (Q40), the reals are already compressed (H.264), and the sample is small.
- **Correction:** Fix the numbers. Add per-response video-bootstrap CIs. Report a dose-response curve over Q ∈ {95, 85, 75, 60, 40}. Phrase it as "sensitivity to induced one-class degradation".

#### M10. Training experiments: what the evidence actually shows [SUPPORTED]
- **Nuisance erasure.** The null result is well controlled (random-concept and shuffled-identity controls match the "gain"). The supported conclusion: the gain on the reconstruction benchmark comes from reconstruction negatives (A2 alone 0.625) plus a rank-8 projection of any kind, not from removing identity. Keep it; it is a good negative result. However:
  - the 3-seed spread is not reported in this draft;
  - the claim "identity leakage is not what limits performance" is broader than one linear eraser on one benchmark supports.
- **Reconstruction negatives:**
  - **Confounded with family.** Clean -0.7 vs leaky +2.2 is fully confounded with family (all clean sets are face-swap). Within face-swap only, the gain is about 0 everywhere. The family pattern (editing +10.3, synthesis +4.5) is equally consistent with "VAE-decoder traces resemble diffusion and GAN upsampling traces". That is a genuine shared generator trace, not a shortcut.
  - **Driven by a few sets.** The A2 − A1 difference correlates with leak at Pearson 0.33 and Spearman 0.48 (recomputed). Per-family standard deviations are large (reenactment SD 7.7 over 6 sets; editing SD 9.0 over 3), so family means rest on one or two sets each (TPSM +12.8, CollabDiff +20.0, WhichFaceIsReal +18.1).
  - **The benchmark is not independent.** The reconstruction benchmark uses the SDXL-VAE and training uses the SD-1.5 VAE. They are related autoencoders of the same family, trained for latent diffusion, so the benchmark is not an independent generalisation test. The paper admits this in Section 9. It must not be presented as evidence of generalisation.
  - **The A2f test is on a different model.** It is on ViT-B/16 (12 epochs), while the abstract's gains are for ViT-L/14. "Removes about a fifth of the largest gains" (CollabDiff 18.0 → 14.4, StyleCLIP 11.9 → 9.9) is about B/16 and should say so.
- **Correction:** Report seed-level results (per-set mean ± SD over 3 seeds, sign consistency), family effects with family fixed effects, and an independent reconstruction model (E6).

#### M11. FF++ identity overlap: the effect size is in points, not AUROC [VERIFIED]
- **The unit is missing.** `60_ffpp_identity_effect.py` prints `(a_cl - a_all)*100` "points", and `MASTER_PIPELINE.md` l. 671 says "-0.14 to -0.25 points". The manuscript drops "points", so a reader takes it as 0.14–0.25 AUROC (from about 0.97 to about 0.75), which this audit request also assumed. The real effect is **0.0014–0.0025 AUROC**, which is negligible.
- **The threshold is not validated.** In `identity_overlap.md`, the reference row ("FF++ train real vs other train videos") has **80%** of videos with cosine ≥ 0.45. Either that comparison includes same-identity derivatives (Face2Face and NeuralTextures fakes keep the identity, with cosine 0.73–0.81 per the pipeline log), or 0.45 is lax. Only the middle frame of each video is used.
- **Implication for generalisation claims:** External sets show 0% overlap with FF++ training identities, so cross-dataset claims are **not** threatened. The overlap affects only in-domain FF++ numbers and the validation threshold.
- **Correction:** Write "-0.14 to -0.25 AUROC points". Validate the threshold on a labelled identity set, or use known FF++ identity lists. Report in-domain results on an identity-disjoint FF++ test subset as the main in-domain number, with the official split second.

#### M12. No reference list; one open literature TO-DO [VERIFIED]
- The manuscript ends at Appendix A. In-text citations (GenD WACV 2026, Pagon et al. arXiv 2606.26384, Choi et al. ACM WDC 2025, Keuper and Keuper 2025, Smeu et al. CVPR 2025, Sundara Rajan and Lee ICML 2025, and others) have no full bibliographic entry. **None of these could be verified in this audit** (no literature lookup was done). Every one must be checked against the publisher or arXiv record before submission.
- The Pagon et al. paragraph is marked "TO DO".

#### M13. External detectors are evaluated outside their intended preprocessing [SUPPORTED / UNVERIFIED]
- All external detectors are run "on our crops" at 224 × 224 with one face-alignment margin. The official SBI pipeline uses EfficientNet-B4 at 380 px with its own crop margin. Xception in DeepfakeBench is 256/299. Effort and Forensics Adapter are CLIP-224 models, so they match our pipeline best.
- **Consequence:** CNN detectors may be handicapped. That would *create* the "CLIP beats CNN" coarse ranking that result (1) calls robust. Section 9 also says "the checkpoint selection of external detectors was not verified".
- **Correction:** For each external detector:
  - (a) document official input size, normalisation, alignment and margin;
  - (b) run it on Celeb-DF with its **official** preprocessing and compare with its published number;
  - (c) report both, or show that our preprocessing is within a few points.

#### M14. Numbers in the manuscript that do not match the repository [VERIFIED]

| claim in manuscript | repository |
|---|---|
| DFDC "2,267 videos" | `eval_dfdc.csv`: **2,238** videos (815 real, 1,423 fake) |
| Celeb-DF++ "840 fake and 178 real videos" | `eval_celebdfpp.csv`: **797** fake, **173** real videos (7,419 crops matches) |
| DeepSpeak per generator: FaceFusion 0.66, Diff2Lip 0.75, HelloMeme 0.82, LivePortrait 0.83, LatentSync 0.86, MEMO 0.87 | Only in `MASTER_PIPELINE.md` l. 644 (no output file). `leak_probes.csv` `dsraw_*` gives 0.75, 0.82, 0.91, 0.90, 0.91, 0.92 (later run, 640 × 480 reals only). **Unverifiable as written.** |
| Section 4 "at most 1,000 to 3,000 frames per class" | 1,000 per class for all sets except DeepSpeak (3,000) |
| Injection "300 real videos" | 176 (Celeb-DF), 230 (DFDCP), 300 (DFD, DFDC) |
| "face-free probe … 0.996 to 1.0" | All-feature probe; border probe 0.57–0.94 |
| Abstract "CLIP-based detectors beat CNN detectors everywhere" | False per set: on MidJourney, CORE 0.795, Capsule 0.810 and FFD 0.764 beat L14 A1 0.622 and Forensics Adapter 0.447; similar on Wav2Lip and SadTalker (`full_audit.md` §1) |
| Abstract "obtain four results" | Five are listed |

### Moderate

- **D1. Probe AUROCs below 0.5 are dismissed** [VERIFIED]. DeepFaceLab colour 0.22, DFDCP colour 0.35, matched DeepFaceLab border 0.29 are called "about 0.5". A pooled out-of-fold AUROC of 0.22 means the folds disagree systematically: label-correlated group structure, or a calibration shift between folds. It is not an absence of signal. Report the mean per-fold AUROC and a permutation-null distribution (shuffle labels within groups, 200 times).
- **D2. The compression feature includes the on-disk file size** (`os.path.getsize`) [SUPPORTED]. If classes are stored in different formats or compressors, this is a storage artifact that the detectors never see. Check the file extension and encoder per class and set. Recompute the compression group from decoded pixels only (PNG re-encode with fixed settings, or a JPEG-quality estimate).
- **D3. Propensity-matching diagnostics are missing** [VERIFIED]:
  - **Little data kept in some sets.** The share of fakes kept is as low as 2.3% (StyleCLIP), 3.7% (CollabDiff), 11.5% (SD 2.1) and 12.3% (PixArt), so the matched AUROC describes a different, unrepresentative subpopulation (the overlap region).
  - **No balance checks.** Standardised mean differences per covariate before and after are not reported, nor caliper sensitivity (0.1, 0.2, 0.5 SD).
  - **The held-out check is not independent.** The "held-out" border probe uses colour, sharpness and frequency statistics of the border, which correlate strongly with the matched whole-crop statistics.
  - **Other diagnostics are missing:** effective sample size, overlap plots, and the replacement policy (the code is greedy without replacement; the manuscript does not say so).
- **D4. Celeb-DF++ (Section 5.8):** frame-level AUROC; strong class imbalance (1,351 real vs 230–320 fake crops); 22 detectors (no UnivFD); "9 strongest" defined by clean-set mean, a different rule from Section 5.3. Report video-level results with per-set CIs, and use the same detector pool as the main analysis.
- **D5. Two scripts give different leak values for the same set** (C4), and neither has a CI. Fix by repeated probe runs (5 × 5-fold with different splits) and reporting mean ± SD.
- **D6. Section 9 says "a stronger probe could find more leakage, never less."** This is wrong in finite samples, because a stronger probe can overfit or have higher variance. Under C5 it would also find more *genuine* manipulation signal. Remove it.
- **D7. The abstract's "2.8 points on average" for downsizing** is the mean absolute response over the 18 detectors with base ≥ 0.74, not the mean AUROC change over all 24. Say which.

### Minor

- **N1.** File `draft_v4` but header "DRAFT v3 (2026-10-26)". The header also says "Not yet checked by a co-author".
- **N2.** Table order in the text: 1, 2, 3, 4, 6, 7, 5. Table 5 sits in Section 6.2 after Table 7. Renumber in order of appearance.
- **N3.** References to internal files (`paper/draft.md`, Section 6; `outputs/...`; `docs/...`) inside the paper body. A submission needs self-contained methods (move them to supplementary material with a code/data availability statement).
- **N4.** Section 7 is five bullets without n, CI or method. Either give each a short paragraph with numbers and uncertainty, or move it to the supplement.
- **N5.** Section 5.3's table header says "bootstrap over 11 independent real-image sources", but rows 2 and 4 say "set-level; cluster CI not recomputed".
- **N6.** Inconsistent naming: "DFB-SRM", "DFB SRM", "DeepfakeBench SRM"; "ViT-L/14 baseline" vs "L14 A1".
- **N7.** "Our ViT-L/14 baseline reproduces the published GenD recipe": Celeb-DF 0.940 vs published 0.960 is 2 points lower. Write "approximately reproduces (−2.0 on Celeb-DF, +1.1 on DFDC)".
- **N8.** The abstract is about 400 words, too long for most venues (typically 150–250).

---

## C. Verified errors vs potential concerns

**Directly confirmed by the files:** C1, C2, C3 (code plus output), C4 (both probe files), C6, C7 (manifests), M1, M2 (cluster definitions in code), M3 (manifest video IDs), M4, M5, M6, M8 (byte-identical probe rows; source file of the "largest changes"), M9 (all seven points), M11 (unit), M12, M14 (all rows), D1, D3, N1–N6.

**Methodological weaknesses the evidence supports, but whose size is not measured:** C5 (border band contains facial regions; whole-image generators), M7, M10, D2, D4.

**Potential issues that need more files or experiments:**
- M13: official preprocessing per external detector, and the checkpoint provenance.
- Whether CollabDiff and StyleCLIP reals are the same CelebA images (needs hashes or DF40 metadata).
- Whether DF40 FOMM, TPSM and UniFace fakes were generated from the same Celeb-DF videos as the shared reals (needs DF40 generation metadata).
- Whether crop files differ in format or encoder between classes (D2).
- The provenance of the DeepSpeak per-generator values in the manuscript (the run output is missing).
- The bibliographic details of every citation (M12).

---

## D. Correction roadmap

Priority: P0 must be done before any rewriting; P1 before submission; P2 strongly advised.

### Phase 1: Numerical and statistical corrections
| # | task | priority | depends on |
|---|---|---|---|
| 1.1 | Fix source IDs in all DF40 manifests (real crops → true Celeb-DF video ID) | P0 | — |
| 1.2 | Rerun leak probes with repeated grouped CV (5 repeats × 5 folds), report mean ± SD and a permutation null; one script, one sample definition, used by every section | P0 | 1.1 |
| 1.3 | Implement a two-stage cluster+video bootstrap and a CR2/wild-cluster regression, plus a LOCO table; drop intervals for groups with fewer than 5 clusters | P0 | 1.1 |
| 1.4 | Recompute Tables 3, 4 and 6, Sections 5.5 and 5.7, and the family effects with 1.3; one method throughout | P0 | 1.2, 1.3 |
| 1.5 | Multiplicity: declare the confirmatory set → Holm; exploratory → BH/BY; report adjusted values | P1 | 1.4 |
| 1.6 | Add per-set video-bootstrap CIs (AUROC, probe) to all per-set tables | P1 | 1.1 |
| 1.7 | Recompute Table 2 on the 7 changed sets and the "largest changes" on 21 × 24 | P1 | — |
| 1.8 | Fix every row of the M14 table and all of M9 | P0 | — |

Bootstrap sketch for 1.3:
```
for b in 1..B:
    C* = sample clusters with replacement (size K)
    for each cluster c in C*:
        for each set s in c:
            V* = sample videos of s with replacement, stratified by label
            AUC*[d,s] = AUROC(video-mean scores of V*)   for every detector d
    statistic*[b] = f(AUC*, weights = cluster multiplicities)
report percentile or BCa interval; add LOCO: statistic computed with each cluster removed
```
With K = 11 clusters where one cluster holds 63% of the sets, also report the statistic **with and without `celebdf_pool`**. If the conclusion depends on that one cluster, say so.

### Phase 2: Dataset and provenance
| # | task | priority |
|---|---|---|
| 2.1 | Provenance table (below), one row per set | P0 |
| 2.2 | Hash-based check of shared reals across all sets (CollabDiff vs StyleCLIP; DFDCP vs DFDC actors; Celeb-DF++ vs Celeb-DF) | P0 |
| 2.3 | Settle the count: 30 test sets + 2 in-domain references; K independent real sources (one number) | P0 |
| 2.4 | Document file format and encoder per class and set (D2) | P1 |

Provenance table columns: set · real source (dataset, version, split) · real n videos/images · fake source images or videos (what the generator was given) · generator / method · family · native real resolution · native fake resolution · real codec history (e.g. H.264 → PNG) · fake codec history · stored format · identities (count; overlap with FF++ train) · source-video overlap between real and fake · shared-source cluster ID · licence / access.

### Phase 3: Experimental methodology
| # | task | priority |
|---|---|---|
| 3.1 | Official-preprocessing check for each external detector (M13) | P1 |
| 3.2 | Video-level evaluation everywhere; frame-level only as an appendix | P0 |
| 3.3 | Identity-disjoint FF++ in-domain test; validate the ArcFace threshold | P2 |
| 3.4 | Choose the detector pool for the rank analyses without looking at the test sets; one independent detector per family | P0 |
| 3.5 | Matching diagnostics (SMD, kept share, caliper sensitivity, overlap plots) | P1 |

### Phase 4: Additional experiments
See Section E.

### Phase 5: Interpretation and claims
| current claim | problem | defensible version |
|---|---|---|
| "Source leakage in 30 test sets" / "24 of 30 sets leak" | Separability ≠ leakage (C5) | "24 of 30 test sets can be separated at AUROC ≥ 0.70 by classifiers on low-level image statistics; in at least N sets the construction differs (native-size mismatch …), which shows construction leakage there." |
| "The coarse ranking is robust … because CLIP-based detectors beat CNN detectors everywhere" | Interval invalid (C3); "everywhere" false; preprocessing may favour CLIP (M13) | "Averaged over sets, CLIP-based detectors rank above the older CNN detectors on both groups; per-set exceptions exist (MidJourney, Wav2Lip)." |
| "Fine ranking is not robust (0.27)" | Selection, ties and few independent detectors (M6) | "With only k independent strong detectors, the data cannot establish whether their order is stable." |
| "(5) An intervention … shows the dependence causally" | Shows sensitivity to an induced degradation, not dependence on natural leaks (C6) | "Compressing only one class of a clean set moves most detectors' AUROC, in opposite directions for different detector families; this shows a vulnerability, not that natural benchmark scores are inflated." |
| "Detectors differ in how much they gain on leakier sets" | Confounded with family; leak measured with error (C4, M7) | "Detector-by-separability interactions exist but cannot be separated from detector-by-family interactions with these sets." |
| "Reconstruction negatives help on synthesis and editing" | Few sets; VAE-trace similarity; family confound (M10) | "Reconstruction negatives raise AUROC on sets whose fakes are fully generated (+4.5 synthesis, +10.3 editing over 8 and 3 sets, carried by 2–3 sets) and do not help face-swap or reenactment." |
| Conclusion: "much of the real-vs-fake signal sits in how the set was assembled" | Contradicted by Section 5.7 (C6) | Delete or restrict to the sets with a demonstrated construction contrast. |

### Phase 6: Related work and novelty
- Read Pagon et al. and DF40's resolution analysis in full and close the TO-DO.
- Build a comparison table: prior work · datasets · method (probe? matched counterfactual? intervention?) · finding · limitation · what this paper adds. Topics to cover, with each reference to be **verified before citing**:
  - dataset bias in general (e.g. Torralba and Efros, "Unbiased look at dataset bias", CVPR 2011);
  - shortcut learning (Geirhos et al., Nature Machine Intelligence 2020);
  - frequency and upsampling artifacts of generators (e.g. Frank et al., ICML 2020; Durall et al., CVPR 2020);
  - cross-generator generalisation of synthetic-image detectors (e.g. Wang et al., CVPR 2020; Ojha et al., CVPR 2023, already cited);
  - identity leakage in deepfake detection (Implicit Identity Leakage, CVPR 2023, named in the project docs);
  - JPEG and format bias in generated-image datasets (Grommelt et al., already cited);
  - reconstruction-based training (Rajan et al.; Chen et al., already cited).
- Novelty claim to defend: "a face-free (outer-band) source-only probe *combined with* a matched counterfactual, a one-class intervention, and propensity-matched re-scoring over 24 detectors". Each element alone has precedents. The combination and the null result of Section 5.7 are the contribution.

### Phase 7: Reproducibility
The paper must state:
- dataset versions, splits and inclusion rules per set (the provenance table);
- the frame-sampling rule (8 frames/video? uniform?);
- the face detector (insightface buffalo_l), alignment, margin and crop size;
- resize kernel and normalisation per detector;
- checkpoint source and SHA-256 per external detector;
- every training hyperparameter and seed;
- software versions (PyTorch, CUDA, timm/open_clip, sklearn) and GPU;
- probe hyperparameters (HistGradientBoosting, `max_iter` 150; the 46 features);
- matching settings (greedy, no replacement, caliper 0.2 SD logit);
- bootstrap B, seed and resampling unit.

Release: per-video prediction files for all detectors and sets, manifests with source-video and identity IDs, and the probe feature matrices.

### Phase 8: Rewriting and formatting
Do this only after phases 1–5:
- new title and abstract (≤ 250 words);
- renumber tables;
- self-contained methods; a supplement for per-set tables;
- a full reference list;
- version header removed;
- limitations rewritten from Section D phase 5.

---

## E. Additional experiments with clear scientific value

**E1. Same-pipeline real control (separates construction leakage from generator evidence).**
- *Design:* For the 18 sets with shared Celeb-DF reals, build a "real-vs-real" control: Celeb-DF reals vs Celeb-DF reals passed through each fake set's *non-generative* processing (resize to that set's native fake size and back, the fake set's storage format and codec). Run the same probe.
- *Expected evidence:* Probe AUROC near 0.5 means the processing alone does not separate the classes, so the remaining separability in the real-vs-fake set comes from the generator. A high AUROC means construction leakage.
- *Supports:* The split between C5 categories 2 and 3, per set. This is the single most useful new experiment.

**E2. Source-held-out evaluation.**
- *Design:* Use leave-one-cluster-out for every analysis, and inside `celebdf_pool`, split by Celeb-DF source video or identity so that no real or fake crop from the same source video is in two folds (probe and any trained component).
- *Supports:* Whether the conclusions depend on the one dominant cluster.

**E3. Dose-response and symmetric controls for the injection.**
- *Design:* JPEG Q ∈ {95, 85, 75, 60, 40} and downscale factors {0.75, 0.5, 0.33}, applied (a) to reals only, (b) to fakes only, (c) to both. Use the four clean sets, video bootstrap, and all 24 detectors.
- *Expected evidence:* A monotone dose-response with (c) ≈ base would show that the response is caused by the *asymmetry*. If (c) also moves AUROC, the detector is quality-sensitive, not shortcut-using.
- *Supports:* A properly scoped causal statement about detector sensitivity.

**E4. Border-masked and face-only detector evaluation.**
- *Design:* Evaluate every detector on (a) crops with the outer 20% band replaced by a constant or blurred value, and (b) a tight central face crop resized back to 224.
- *Supports:* Whether detectors use context outside the manipulated region. This is direct evidence for or against the shortcut claim that does not depend on the probe.

**E5. Probe on balanced within-family contrasts.**
- *Design:* Within face-swap only (11 sets plus the 7 Celeb-DF++ swaps) and within reenactment only (6 DF40 sets plus 14 Celeb-DF++ sets), fit AUROC ~ separability with detector interactions.
- *Supports:* A separability effect that is not confounded with family (C4). Celeb-DF++ is the key resource because it holds the reals fixed.

**E6. Independent reconstruction model for the reconstruction-negative claim.**
- *Design:* Train A2 with an autoencoder from another family (for example a VQ-GAN or a non-SD VAE) and test on reconstructions from SD-1.5, SDXL and the other model, crossed. Use 3 seeds; report per-seed results.
- *Supports:* Whether the gains are a decoder fingerprint or a generic trace of generated images. Optional if the claim is scoped down; required if "reconstruction negatives improve generalisation" stays in the paper.

**Not recommended:** more detectors from the same families, more seeds of the B/16 ablations, or new training ideas. None of these addresses the core validity problems.

---

## F. Revised research narrative (what the evidence supports today)

**Central question.** *How much of the cross-dataset AUROC of face-deepfake detectors can be reproduced by classifiers that use only low-level image statistics? Do the detectors' scores and rankings change when those statistics are controlled?*

**Contributions the data can carry:**
1. A per-set, per-feature-group separability audit of 30 test sets, with uncertainty and a provenance table. It identifies the subset of sets where separability comes from construction (native-size mismatch, separate real sources), which is leakage in the strict sense.
2. A one-class degradation experiment. Detector families react in opposite directions to compression asymmetry, which is a concrete robustness weakness, with a dose-response curve.
3. A leak-controlled re-scoring (propensity matching plus matched copies) that finds **no** material change in detector scores or pairwise gaps. This is an honest and useful negative result: rank differences between set types are better explained by manipulation family than by the measured cues.
4. Controlled negative results for two training ideas: erasure gains are reproduced by meaningless erasures; reconstruction negatives help only on fully generated images.

**Suggested structure:** 1 Introduction → 2 Related work (with comparison table) → 3 Data and provenance → 4 Separability audit (with E1) → 5 Detector sensitivity to induced degradation (E3, E4) → 6 Leak-controlled re-evaluation (matching, counterfactuals, family-controlled models) → 7 Training-component controls → 8 Recommendations → 9 Limitations → References → Supplement (per-set tables, CIs, diagnostics).

Possible title: *"Low-Level Separability in Face-Deepfake Test Sets: an Audit, a Degradation Test, and Leak-Controlled Re-evaluation of 24 Detectors."*

---

## G. Submission-readiness checklist

**Numbers and statistics**
- [ ] Every CI in the abstract, the tables and the text comes from the same, named method.
- [ ] The cluster bootstrap is replaced by a two-stage bootstrap or CR2 / wild-cluster inference; LOCO is reported; no interval is given for groups with fewer than 5 clusters.
- [ ] Probe leak values have CIs; one probe run is used throughout; the clean/leaky assignment is shown to be robust or replaced by a continuous model.
- [ ] Holm (confirmatory) and BH/BY (exploratory) adjustments are reported.
- [ ] Per-set video-bootstrap CIs are in the supplement.
- [ ] Every row of M14 and every item of M9 is fixed.
- [ ] Table 2 is recomputed on changed sets only; the "largest changes" are recomputed on the full matrix.
- [ ] "-0.14 to -0.25 AUROC points" carries its unit.

**Data**
- [ ] The provenance table is complete; shared reals are checked by hash.
- [ ] Manifests carry the true source-video ID for every real crop; probes and bootstraps are grouped by it.
- [ ] One count of sets (30 + 2 references) and of independent sources everywhere.

**Method**
- [ ] Video-level AUROC everywhere in the main text.
- [ ] Official preprocessing is checked for each external detector.
- [ ] The detector pool for the rank analyses is chosen without the test sets and contains only independent detectors.
- [ ] Matching diagnostics are reported.

**Claims**
- [ ] "Leakage" is used only where a construction contrast is shown; elsewhere "low-level separability".
- [ ] No causal language except for the injection, scoped to induced degradation.
- [ ] The Section 5.7 null result appears in the abstract and conclusion.
- [ ] Family confounding is stated wherever the clean/leaky contrast is used.
- [ ] The reconstruction-negative claim is scoped to fully generated fakes, with seed-level results.

**Manuscript**
- [ ] Correct version header; tables numbered in order; abstract ≤ 250 words.
- [ ] The related-work TO-DO is closed; a comparison table is included.
- [ ] A complete, verified reference list.
- [ ] Methods are self-contained; internal file paths moved to a code/data availability statement.
- [ ] Reproducibility details (Section D, phase 7) are in the paper or the supplement.
