# Phase 5 results: interpretation and claims

Date: 2026-12-04. This document follows the Phase 5 plan in `paper/AUDIT_draft_v4.md`, Section D ("Interpretation and claims").
- **What it does:** checks every substantive claim of `paper/draft_v4.html` against the evidence of Phases 1–4 and the re-check, and gives the version the evidence supports.
- **The manuscript has not been edited.** Rewriting is Phase 8. Nothing is committed.
- **Sources:**
  - every number below is taken from `paper/PHASE1_RESULTS.md` to `PHASE4_RESULTS.md` or their output tables;
  - the numbers were re-checked in `paper/RECHECK_PHASE1_4.md`;
  - three counts were computed for this document: the CLIP/CNN per-set comparison and the E1 classification, from `phase1/auroc_matrix_v1.csv` and `phase4/e1_real_control.csv`.
- **No new experiment** was run for Phase 5.

**Status legend:**
- **holds:** supported as stated.
- **holds, rescope:** supported only with narrower wording.
- **wrong number:** the claim stands but the number changes.
- **not supported:** the claim must go.
- **not re-tested:** Phases 1–4 did not examine it; it stays the authors' claim and must be checked before submission.

## 1. Decisions the rewrite needs

### 1.1 Terminology: "leakage" vs "separability" (audit C5) — **decided 2026-12-04: separability framing**

**Decision (authors, 2026-12-04):** the paper uses **"low-level separability"** as its central term. "Construction leakage" is used only for the sets listed below where a construction contrast is demonstrated. The title, abstract, conclusion and every "leak"/"leaky" in the text follow this in the Phase 8 rewrite. Variable names in code and output files (`leak_v1`, `leak_v2`, …) are unchanged.


The probe measures **low-level separability**. E1 shows that separability has two different sources: the set's non-generative processing, and the generator. The paper should use two terms.
- **"Low-level separability"** (or "source-only AUROC"): the probe value of any set.
- **"Construction leakage":** only for sets where a construction contrast is *demonstrated*. Two kinds of evidence qualify:
  - **Documented** (Phase 2 provenance): real and fake sources differ in native size or format in 8 DF40 sets: CollabDiff, StyleCLIP, MidJourney, WhichFaceIsReal, e4e, PixArt, SD 2.1, HeyGen. The real sources also differ (CelebA / FFHQ / Celeb-DF).
  - **Reproduced** (E1): re-encoding real faces the way a set's fakes are stored (no generator) separates real from real at AUROC ≥ 0.70 and reproduces most of the set's own real-vs-fake separability.
    - **13 Celeb-DF++ sets, faithful control:** DaGAN, EDTalk, EchoMimic, FLOAT, FSRT, HyperReenact, IP_LAP, LIA, MCNET, Real3DPortrait, TPSMM, SadTalker, LivePortrait. The control reproduces 59%–100% or more of the real-vs-fake separability (scale from 0.5), with lower CI bound ≥ 0.71.
    - **3 DF40 sets, approximate control:** HeyGen, MidJourney, WhichFaceIsReal (≥ 97%).
    - **5 DF40 sets, part only:** CollabDiff, e4e, StyleCLIP, PixArt, SD 2.1 (25–68%). Their remaining separability is evidence about the generator.

  Celeb-DF, the Celeb-DF++ face-swap sets and AniTalker have a low control or are not separable themselves.
- **Effect on the paper:** the title, abstract and conclusion use "source leakage in 30 test sets". That wording is not supported.

### 1.2 The clean/leaky split (open item from Phase 1) — **decided 2026-12-04: continuous main analysis, split descriptive only**

**Findings:**
- **The split is fragile.** Three probe variants give three different splits (Phase 1 §10), and 4 sets have a CI straddling 0.70 (DFDC, DeepFaceLab, SadTalker, FSGAN).
- **The cut-off was chosen after seeing results** (the paper's own limitation).
- **Within a family, separability matters only in reenactment** (E5): +0.405 logit-AUROC per +0.1 leak on Celeb-DF++ reenactment, identity CI [+0.32, +0.51], with generators resampled [+0.22, +0.82]. In face-swap the CIs include 0.

**Decision (authors, 2026-12-04), as recommended:**
- Make the main analysis **continuous**: separability (grouped probe v2) plus method family, with detector interactions reported as exploratory (Phase 1 §3.3; E5).
- Keep the binary split only as a **descriptive** grouping, defined once as grouped probe v2 < 0.70, with the 4 straddling sets marked.
- The Section 5.7 split (probe of `scripts/61` on its own sample) must be named where used, or replaced by the v2 split.

### 1.3 Unit and inference

**Video-level AUROC everywhere in the main text** (Phase 3.2). Frame-level numbers in Sections 5.7 and 5.8 become supplement.

**One inference method:** two-stage BCa (clusters, then source units) with LOCO. No interval for groups with fewer than 5 clusters.

## 2. Claims ledger

### 2.1 Title, abstract and conclusion

| # | claim (location) | status | evidence | defensible version |
|---|---|---|---|---|
| A1 | "Source Leakage in 30 Test Sets" (title) | not supported; replace (separability framing decided) | §1.1; E1 | "Low-Level Separability in Face-Deepfake Test Sets: …" (audit F) or similar. "Leakage" only for the sets of §1.1. |
| A2 | "24 of 30 sets can be separated at AUROC 0.70 or higher and 16 at 0.85 or higher" | holds, rescope | Phase 1 §2 (v2: 24 / 16; Table 1: 24 / 16; re-check) | Keep the counts with the grouped probe and CIs; say 4 sets straddle 0.70. Call it separability, not leakage. |
| A3 | "only Celeb-DF, DFDCP, DFDC, DFD, DF40-DeepFaceLab and DF40-FSGAN stay below 0.70" | wrong (probe-dependent) | Phase 1 §2 | Grouped probe: Celeb-DF, DFDCP, DFDC, DFD, FSGAN, **SadTalker**; DeepFaceLab moves to ≥ 0.70 (0.72 [0.62, 0.80]). |
| A4 | "On several DF40 subsets the cause is visible in the construction: 178x218 real images are paired with 512 or 1,024 px fakes" | holds | Phase 2 §2.3; E1 | Keep, with the 8-set list. Add that E1 reproduces the separability from the processing alone in 13 Celeb-DF++ sets and (approximately) 3 DF40 sets, and only partly in 5 DF40 sets. |
| A5 | (1) "The coarse ranking is robust: rank agreement 0.83 (95% CI 0.74 to 0.89), because CLIP-based detectors beat CNN detectors everywhere" | holds, rescope; CI and "everywhere" wrong | Phase 1 §3.1; Phase 3 §1 (3.1, official crops 0.80) | "Averaged over sets, CLIP-based detectors rank above the older CNN detectors on both groups (rank agreement 0.83, BCa 95% CI 0.69–0.91 with Table 1 values, 0.48–0.90 with the grouped probe; 0.80 with official crops)." The CLIP group's mean AUROC is below the CNN group's on MidJourney, SadTalker and Wav2Lip, where the best CNN also beats the best CLIP model. Note that preprocessing slightly favours the CLIP-224 detectors (Phase 3 3.1). |
| A6 | (2) "The fine ranking is not: among the nine strongest detectors the agreement falls to 0.27 (0.03 to 0.63)" | not supported | Phase 1 §3.1 (0.27 [−0.17, 0.60]; v2 0.17 [−0.37, 0.42]); Phase 3 §3.4 (one per family: 0.38 [−0.65, 0.57]; 0.31–0.79 over the 75 member choices) | "With only 8 independent detector families, the data cannot establish whether the order of the strongest detectors is stable." |
| A7 | (3) "Resolution- and compression-matched versions … leave rankings intact (Kendall tau 0.86 to 0.97) … single-set AUROCs move by up to 35 points" | wrong number | Phase 1 §4 | Pair-min is pixel-identical for 17 of 24 methods. On the 7 that changed: τ 0.93, mean \|change\| 1.7 points. 128 px: 0.86 / 2.3; JPEG: 0.88 / 4.0. Largest changes: −34.7 (UnivFD linear / MidJourney), −34.3 (SBI / StyleGAN3), −25.3 (SBI / StyleCLIP), −22.8 (L14 A2 and UnivFD / CollabDiff). Also add that e4e, FOMM, TPSM and UniFace fakes come from the same Celeb-DF videos (Phase 1 §5, C7), so "different real sources" is wrong for them. |
| A8 | (4) "detectors differ in how much they gain on leakier sets: frozen-CLIP linear probes +3.5 … Forensics Adapter −2.8" | not supported | Phase 1 §3.3 (no interaction survives Holm/BH; unstable with family effects); E5 | "Detector-by-separability interactions cannot be separated from detector-by-family interactions with these sets. Within reenactment, where separability is largely construction (E1), AUROC rises with separability for all detectors on average (E5). Individual detectors deviate from that common slope in 13 of 24 cases with identity resampling, but only 6 of 24 when generators are also resampled." Report as exploratory. |
| A9 | (5) "An intervention … shows the dependence causally … 5 points or more for 17 of the 24 … up to 31 … 16 detectors read compression as a cue for 'real' … shrinking … 2.8 points on average" | holds, rescope; numbers wrong; "causally … dependence" not supported | Phase 1 §7 (17 of 24 ≥ 5 points; largest 42.1; 17 read JPEG as real, SPSL none; 18 detectors mean \|response\| 11.2 JPEG vs 2.8 down); E3 | "Compressing only one class of four clean sets moves the AUROC of most detectors, in opposite directions for different detector families (six CLIP models read compression as 'fake', 17 detectors as 'real', SPSL neither). The response is monotone in dose for most detectors. Degrading both classes also lowers AUROC by 1–11 points, so part of the response is general quality sensitivity." This shows a vulnerability to class-asymmetric quality. It does not show that natural benchmark scores are inflated. |
| A10 | "Nuisance erasure … apparent gain that random-concept and shuffled-identity erasure reproduce" | not re-tested | — | Keep as the authors' result; Phases 1–4 did not re-examine it. |
| A11 | "Reconstruction negatives help on synthesis and editing sets (+4.5 and +10.3 over 8 and 3 sets) … do not help on face-swap (−0.7) and reenactment (−1.3) … cost 2 points on WildDeepfake" | holds, rescope | Phase 1 §3.4 (family means not estimable beyond these sets; face-swap −0.7 [−1.5, −0.1] with 5 clusters); E6 | "Reconstruction negatives raise AUROC on the fully generated sets of DF40 (synthesis +4.5 over 8 sets, all positive; editing +10.3 over 3 sets, carried by individual sets) and slightly lower it on face-swap sets. The gain on reconstructions is specific to the autoencoder used for training: SD-1.5 negatives lower AUROC on SDXL reconstructions by 5.7 points at pilot scale, and VQ negatives gain 19.3 on VQ but lose on SD-1.5 (E6)." Do not claim improved generalisation. |
| A12 | "a frequency-matched variant removes only about a fifth of the largest gains" | not re-tested | — | Keep as the authors' result. |
| A13 | Conclusion: "much of the real-vs-fake signal sits in how the set was assembled" | not supported as general | §1.1; Phase 1 §8; E2 (matched re-scoring barely moves detectors); E4 | Restrict: "In the sets with a demonstrated construction contrast (§1.1), low-level separability comes largely from how the set was assembled. Controlling the measured cues barely changes detector scores or pairwise gaps." |
| A14 | Conclusion: "the coarse detector order is supported (cluster interval lower bound 0.40)" | wrong number | Phase 1 §3.1 | The BCa lower bound is 0.69 (Table 1 leak) or 0.48 (grouped probe). Name the method. |
| A15 | Conclusion: "detectors differ in how much they profit from the leak" | not supported | A8 | Remove or replace with the wording of A8. |
| A16 | Contribution 1: "a per-set audit with a face-free probe" | holds, rescope | Phase 1 §6 ("face-free" → "border-only") | "Low-level image statistics, including an outer-band subset"; report with CIs. **Corrected in Phase 7:** the outer band is 20% of the crop side and overlaps the face box by about 8.5% of the side, and the other 38 features use the whole crop. Neither "face-free" nor "border-only probe that never sees the face" (draft §4 and abstract) is accurate; the abstract's "a border-only probe that never sees the face" must change too. |

### 2.2 Results sections

| # | claim (location) | status | evidence | defensible version |
|---|---|---|---|---|
| R1 | Reproduction "DFDC .882, published .871" (§1) | holds, rescope; needs a check | Phase 2 §2.1 | Our DFDC test set is DFDC *training* parts 00–04. The comparison is like for like only if GenD used the same split. **Check the GenD paper before keeping it**; it is not assumed here. |
| R2 | §5.2: "cannot remove the leak, because many fakes come from different real sources" | wrong for 4 sets | Phase 1 §5 (C7) | e4e, FOMM, TPSM, UniFace and the synthesis sets use Celeb-DF-derived sources. For them the remaining separability comes from the generator. |
| R3 | §5.3: rank stability with cluster CIs | wrong method | Phase 1 §3.1 | One method (two-stage BCa), the independent-19 pool, and the one-per-family pool (Phase 3). |
| R4 | §5.4: detectors that profit from the leak | not supported | A8; E5 | As A8. |
| R5 | §5.5: "17 … 9 both" claims flip | wrong number, fragile | Phase 1 §3.2 | 5 of 36 pairs survive Holm under each leak version, with only 2 pairs in common. The count depends on B and on the units: rerun with B ≥ 10,000 (open) before quoting a count. The stable pattern: Forensics Adapter and SBI do *relatively* better on clean sets than the CLIP-LN models and Effort. |
| R6 | §5.6: "face-free probe rises … to 0.996 to 1.0"; "300 real and 300 fake videos"; "base 0.49 to 0.59"; "only SPSL and Meso4 are indifferent" | wrong numbers | Phase 1 §6–7 | "All-feature probe"; the border-only probe rises to 0.57–0.81 (Celeb-DF) and 0.70–0.94 (DFD). Real videos: 176 / 230 / 300 / 300. Base: 0.48–0.64. Only SPSL is indifferent. Add E3's dose-response and symmetric arm. |
| R7 | §5.7: "Mean leak over the 26 falls from 0.825 to 0.553 … 21 of 30 sets" leak-controlled | holds, rescope | Phase 3 3.5; E2 | "After matching, the boosted-tree probe used for matching reads about 0.5. A logistic-regression probe still separates 22 of 26 matched sets (e.g. Celeb-DF 0.65), also with source-held-out folds (E2)." Matching controls the cues *for the matching model*, not separability in general. |
| R8 | §5.7: "changes mean AUROC by at most 1.6 points … CLIP models, Effort and Forensics Adapter by 0.1 or less" | wrong in part | Phase 1 §6, §8 | True for the two L14 models only; B16 models −0.6 to −1.1 (frame), all CLIP models −0.7 to −1.6 at video level. Add intervals: −0.7 [−4.1, +0.2] frame / −0.8 [−1.6, +0.1] video. Name the clean/leaky split used (§1.2). |
| R9 | §5.7: "the measured low-level cues do not explain the clean-versus-leaky differences between detectors" | holds | Phase 1 §8; E2 (identity-grouped: correlation 0.93, τ 0.96) | Keep, with the limit of R7 and video-level numbers. This is the paper's main negative result. |
| R10 | §5.8: "840 fake / 178 real videos"; "9 clean sets" | wrong numbers | Phase 1 §6 | 797 / 173. Grouped probe: 7 clean (BlendFace and LivePortrait move to leaky); 6 of 21 intervals contain 0.70. |
| R11 | §5.8: "fakes re-rendered at another resolution leak"; "SBI 15.6" loss; "no cluster interval is meaningful and none is claimed" | holds, rescope; number changes | E1; Phase 3 §2.6; Phase 1 §6 | E1 confirms the construction explanation directly: in 13 Celeb-DF++ sets, processing alone separates reals from reals as much as real from fake. SBI's leaky-set loss is −31.1 with official crops (−15.6 in the harness). Intervals are possible by resampling identities jointly (`phase1/celebdfpp_ci.md`); give "generators fixed" and "generators resampled". |
| R12 | §5.8: leak "confounded with family here" | holds | E5 | Keep. Add that within the 14 reenactment sets the slope is positive with the reals fixed (E5), and that in those sets the leak is construction (E1). |
| R13 | §6.2 (Section 5.7 text): reconstruction effect "cluster CI: editing +10.3 [+2.1, +14.5] …" | not supported | Phase 1 §3.4 | Family intervals with 2–3 clusters are not estimable; give per-set values with within-set CIs. |
| R14 | §7 supporting analyses (training budget, backbone, temporal, robustness, efficiency) | not re-tested | — | Keep as the authors' results. |
| R15 | §8 recommendations | holds, extend | E1, E3, E4 | Add: run a same-pipeline real-vs-real control (E1) before calling a set leaky; report the symmetric arm of any degradation test (E3); evaluate border-masked views (E4). |

### 2.3 Claims the paper does not make but should (supported by Phases 3–4)

| # | statement | evidence |
|---|---|---|
| N1 | In 13 Celeb-DF++ sets the set's storage format and bitrate alone make reals separable from reals at AUROC 0.72–0.87, reproducing 59% to over 100% of the real-vs-fake separability. | E1 |
| N2 | FF++-trained CNN detectors lose more from masking the border in sets where the border leaks more (13-detector mean, Spearman −0.53, p = 0.003). CLIP-based detectors, SBI and Forensics Adapter do not (+0.27, p = 0.14). | E4 |
| N3 | Detector responses to one-class degradation have detector-specific signs and include a general quality sensitivity (symmetric arm −1 to −11 points). | E3 |
| N4 | Official preprocessing raises every external detector on Celeb-DF (median +2.3, SBI +7.8). Elsewhere the effect is small and mixed, except SBI on Celeb-DF++ reenactment (down on all 14). | Phase 3 3.1, §2.6 |
| N5 | The DFDC test set is DFDC training data (parts 00–04); 19 of the 30 sets plus Celeb-DF++ rest on about 800 Celeb-DF real videos. | Phase 2 §2.1–2.2 |

## 3. Limitations section: what changes

| current | correct |
|---|---|
| "at most 13 independent real sources" | 11 (Phase 1 §6) |
| "−0.14 to −0.25" | "−0.14 to −0.25 AUROC points"; the identity-disjoint FF++ test changes in-domain AUROC by −0.2 to −0.3 points for most detectors (Phase 3 3.3) |
| "The checkpoint selection of external detectors was not verified" | Official preprocessing was checked on Celeb-DF and all sets (Phase 3); checkpoint SHA-256 is still to be listed (Phase 7) |
| "The reconstruction benchmark is built by us with the same VAE family as the training negatives" | Tested: the gain is decoder-specific (E6) |
| "a stronger probe could find more leakage, never less" | A logistic probe separates matched sets that the boosted-tree probe reads as ≈ 0.5 (Phase 3 3.5): probe choice matters in both directions for matched samples |

**Add:**
- **Process:** probe values are separability, not leakage, outside the sets of §1.1. The clean/leaky cut-off was chosen post hoc. Video-level AUROC; per-set intervals are wide (median CI width 19.0 points on HeyGen, 16.2 on DeepFaceLab).
- **Data:** the DFDC test set is DFDC training data.
- **Phase 4 scope:**
  - E1 for DF40 is an approximation from our crops;
  - E3 degrades the 224 crop, not the source video;
  - E4 masks a fixed band;
  - E6 is pilot scale with one non-SD autoencoder.

## 4. What Phase 5 leaves open

1. **Author decisions:** the main framing is decided (§1.1, separability). The clean/leaky split is decided (§1.2: continuous main analysis, split descriptive only). The title is decided (2026-12-04): "Low-Level Separability in Face-Deepfake Test Sets: an Audit, a Real-vs-Real Control, and Separability-Controlled Re-evaluation of 24 Detectors". No author decision from Phase 5 remains open.
2. **Check against the GenD paper** whether its DFDC result uses the same split (R1). Not assumed.
3. **Not re-tested in Phases 1–4:** A10, A12, R14. They stay the authors' claims.
4. **Still to run before a Holm count is quoted (R5):** B ≥ 10,000 head-to-head.
5. **Other open items** from Phases 3–4 (`PHASE4_RESULTS.md` §9) are unchanged.
