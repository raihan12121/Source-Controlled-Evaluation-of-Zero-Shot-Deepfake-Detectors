# Phase 1 results: numerical and statistical corrections

Date: 2026-12-03. This document follows the Phase 1 plan in `paper/AUDIT_draft_v4.md`, Section D.

**Updated after Phase 2** (see `paper/PHASE2_RESULTS.md` §4): the provenance module now groups DF40 FSGAN/FOMM/LIA/TPSM/InSwapper fakes by the identity they show and merges DFD recordings filed under two actors; scripts 72 (5 DF40 sets + DFD), 73 and 76 were rerun and the numbers below are the new ones (old outputs in `outputs/tables/phase1/before_phase2_fix/`). Earlier outputs were not modified: every new file is under `outputs/tables/phase1/`, `outputs/cache_v2/`, or is a new script. The manuscript has **not** been edited. Section 6 lists the corrections it needs.

**Updated after Phase 3** (see `paper/PHASE3_RESULTS.md`). Three points affect the results below:
- **Rank pool:** scripts 73 and 78 now also report a one-per-family detector pool. All other numbers in `hier_v1/v2.md` and `celebdfpp_ci.md` are unchanged (checked by diff).
- **SBI under the evaluation harness:** on Celeb-DF it scores 0.850 instead of 0.928 with its official crop. Across all sets the effect is not one-directional (PHASE3 §2.6): mean −1.1 points over the other 29 sets, and on Celeb-DF++ up on face-swaps but down on all 14 reenactment sets. With official crops for all 16 external detectors, the rank agreements and head-to-head results below change little (point estimates ≤ 0.09; head-to-head differences correlate 0.98–0.99). The Celeb-DF++ SBI leaky-set drop of −15.6 below becomes −31.1.
- **The post-matching "leak ≈ 0.5" of Section 8 depends on the probe:** a logistic regression still separates 22 of 26 matched sets.

## 1. What was built

| item | file | what it does |
|---|---|---|
| 1.1 source provenance | `src/saneclip/provenance.py`, `scripts/70_provenance_check.py` → `phase1/provenance_units.csv` | Derives, from file names, a bootstrap unit (true source video) and a CV group (Celeb-DF identity where readable) for every crop of the 30 sets. Manifests are unchanged. |
| UnivFD predictions | `scripts/71_univfd_preds.py` → `outputs/E0/univfd_L14/{linear,knn}/eval/preds_*.csv`, `phase1/univfd_preds_check.csv` | Rebuilt from cached CLIP features. Linear reproduces all 160 stored AUROCs exactly. kNN differs by ≤ 0.0005 on 15 sets because of top-k tie-breaking on CPU vs GPU. |
| 1.2 probes with uncertainty | `scripts/72_leak_probes_v2.py` → `phase1/leak_probes_v2.csv` | Identity/source-grouped stratified 5-fold, 5 repeats, group-bootstrap 95% CI, per-fold AUROC, 50-permutation null, and columns without the file-size feature. |
| 1.3–1.6 one inference method | `scripts/73_hier_bootstrap.py` → `phase1/hier_v1.md`, `phase1/hier_v2.md`, CSVs | Two-stage bootstrap (11 source clusters, then source units within sets, AUROC recomputed from per-crop predictions), B = 2000, BCa intervals, LOCO, an estimate without the dominant cluster, Holm/BH/BY adjustment, CR2 cluster-robust SEs (df 10) for the leak model, and per-set AUROC CIs for all 24 detectors (`phase1/per_set_auroc_ci.csv`). |
| injection CIs (5.6) | `scripts/76_injection_ci.py` → `phase1/injection_ci.md`, `injection_ci.csv`, `injection_ci_perset.csv`, `injection_ci_check.csv` | Within-set bootstrap of identities / source videos, the same draw for all five variants, the four sets held fixed. |
| matched re-scoring CIs (5.7) | `scripts/77_matched_ci.py` → `phase1/matched_ci.md`, `matched_ci_stats.csv`, `matched_ci_perset.csv`, `matched_ci_seeds.csv` | Frame- and video-level AUROC on 61's matched samples, two-stage BCa (clusters, then source units), plus 5 re-run matchings. |
| Celeb-DF++ (5.8) | `scripts/72_leak_probes_v2.py` (21 sets added), `scripts/78_celebdfpp_ci.py` → `phase1/celebdfpp_ci.md`, `celebdfpp_ci_stats.csv`, `celebdfpp_ci_sets.csv` | Grouped probes, frame- and video-level AUROC, identity bootstrap shared across the 21 sets, with and without resampling of generators. `provenance.py` now links Celeb-DF++ fakes to their Celeb-DF video and identity (Celeb-DF++ only; all earlier results unchanged). |
| 1.7 counterfactual | `scripts/74_counterfactual_v2.py` → `phase1/counterfactual_v2.md`, `phase1/counterfactual_cells.csv` | Table 2 on the full 21 × 24 matrix, with a pixel check of which matched sets actually changed. |

`hier_v1` uses the Table 1 leak values and `hier_v2` the new grouped probe. Both use the cut 0.70.

## 2. Leak probes (item 1.2)

**Grouping by identity changes several values substantially** (Table 1 → v2, all-feature probe):

| set | Table 1 | v2 | v2 95% CI |
|---|---|---|---|
| Celeb-DF | 0.48 | 0.61 | [0.57, 0.66] |
| SadTalker | 0.82 | 0.67 | [0.63, 0.72] |
| Wav2Lip | 0.85 | 0.74 | [0.71, 0.78] |
| SimSwap | 0.84 | 0.76 | [0.73, 0.80] |
| DeepFaceLab | 0.69 | 0.72 | [0.62, 0.80] |

In Table 1, the same person appeared in both training and test folds. That inflated the leak of several face-swap and reenactment sets.

**The clean set changes.** v2: Celeb-DF, DFDCP, DFDC, DFD, FSGAN, **SadTalker**. Table 1: the same four, FSGAN and **DeepFaceLab**. Four sets have a CI that straddles 0.70: DFDC, DeepFaceLab, SadTalker and FSGAN. The binary split is therefore not determined by the data.

**DFDCP is not distinguishable from no leak** (permutation p = 0.10). FF++ test is borderline (p = 0.06). Every other set is above its permutation null (p = 0.02, the floor for 50 permutations).

**The file-size feature matters little** overall. Dropping it lowers DiT (0.85 → 0.79), SiT (0.86 → 0.83) and StyleGAN3 (0.96 → 0.94), and changes no clean/leaky assignment.

**Below-0.5 probe values disappear** with grouped stratified folds. DeepFaceLab colour (0.22 in Table 1) is no longer a problem in the all-feature probe; per-fold and pooled AUROC agree within 0.004 everywhere.

**Counts change slightly:** 24 of 30 sets are ≥ 0.70 under both versions, and 16 under both versions are ≥ 0.85 (corrected by the re-check, `paper/RECHECK_PHASE1_4.md`: the earlier "17 (v2)" predates the Phase 2 DF40 identity fix, which lowered LIA from 0.868 to 0.823).

Caveat: the CI is computed on the repeat-averaged out-of-fold scores, whose AUROC can be slightly above the mean of the per-repeat AUROCs (DFDC: estimate 0.677, interval [0.679, 0.717]). Report the CI together with the SD over repeats.

## 3. Cross-set statistics with one method (items 1.3–1.5)

### 3.1 Rank agreement, clean vs leaky (Spearman of detector mean AUROC)

| pool | leak | estimate | BCa 95% CI | LOCO range | without celebdf_pool |
|---|---|---|---|---|---|
| all 24 | Table 1 | 0.83 | [0.69, 0.91] | 0.74–0.86 | 0.74 |
| all 24 | v2 | 0.83 | [0.48, 0.90] | 0.82–0.85 | 0.82 |
| independent 19 (L14 A1 + all external; chosen without test data) | Table 1 | 0.78 | [0.67, 0.88] | 0.70–0.81 | 0.70 |
| independent 19 | v2 | 0.80 | [0.61, 0.90] | 0.78–0.85 | 0.80 |
| paper's top 9 | Table 1 | 0.27 | [-0.17, 0.60] | 0.08–0.35 | 0.08 |
| paper's top 9 | v2 | 0.17 | [-0.37, 0.42] | 0.12–0.28 | 0.13 |

**Supported:**
- The coarse agreement (about 0.8) holds for both leak definitions and for an independent detector pool. Its lower bound depends on the method: 0.48 to 0.69.
- The fine-order result for the top 9 is not estimable: the interval spans about −0.4 to 0.6.

### 3.2 Head-to-head (36 pairs, clean minus leaky difference, Holm-adjusted)

| leak | flips | unadjusted p < .05 | Holm < .05 | BH < .05 | flip and Holm < .05 |
|---|---|---|---|---|---|
| Table 1 | 12 | 18 | 5 | 11 | 3 |
| v2 | 12 | 15 | 5 | 9 | 2 |

Pairs that survive Holm:
- **Table 1:** Forensics Adapter vs B16 A1 (+6.8, flip); SBI vs DFB UCF (+9.7, flip); UnivFD linear vs SBI (−18.8, flip); L14 A2 vs SBI (−9.5); L14 A1 vs Forensics Adapter (−7.1).
- **v2:** L14 A1 vs Forensics Adapter (−7.5); L14 A2 vs Forensics Adapter (−11.5, flip); Effort vs Forensics Adapter (−10.4, flip); L14 A2 vs SBI (−11.0); Effort vs SBI (−10.0).

**The two lists share only two pairs** (L14 A1 vs Forensics Adapter, L14 A2 vs SBI). **The Holm count is not stable:** with the Table 1 leak it was 2 before the Phase 2 regrouping of DFD units and is 5 after, because several p-values sit at the 1/B floor (Holm 0.018 with B = 2000 and 36 tests). Rerun with B ≥ 10,000 before quoting a count. Which "claims flip" depends on whether DeepFaceLab or SadTalker is called clean. The consistent pattern is that Forensics Adapter and SBI do *relatively* better on the clean sets than the CLIP-LN models and Effort.

Paper's Table 6 pairs under the new method:

| pair | Table 1 leak | v2 leak |
|---|---|---|
| Forensics Adapter vs UnivFD linear | +19.2 [+11.7, +29.1], Holm 0.46 | +16.1 [+8.6, +27.4], Holm 0.30 |
| Effort vs Forensics Adapter | −10.1 [−17.7, −4.9], Holm 0.17 | −10.4 [−18.4, −6.1], **Holm 0.02** |
| SBI vs DFB SRM | +10.4 [+3.2, +19.9], Holm 0.34 | +5.5 [−2.4, +19.4], Holm 1.0 |
| L14 A1 vs L14 A2 | +2.8 [−1.1, +10.6], Holm 1.0 | +4.0 [−0.2, +9.9], Holm 1.0 |

### 3.3 Leak dependence (Table 4), logit-AUROC per +0.1 leak relative to L14 A1

- **Without family effects:** no interaction survives Holm or BH under either leak version. With unadjusted CR2 inference, 3 of 23 have p < .05:
  - L14 A2: +0.29 logit, CR2 p = .003;
  - UnivFD linear: +0.27, p = .04;
  - Effort: +0.10, p = .049.

  Forensics Adapter (−0.31) has a bootstrap p of .02 but a CR2 p of .07.
- **With family × detector effects:** the estimates are unstable. Leaving out one cluster changes them several-fold, and some flip sign (`hier_*.md`, §4b), because within-family leak variation is small and families span 2–5 clusters.
- **Conclusion:** the data do not establish detector-specific leak dependence once multiplicity and family are accounted for. At most, L14 A2 and UnivFD linear are *suggestive*.

### 3.4 Reconstruction negatives, L14 A2 − A1

| group | sets / clusters | mean | inference |
|---|---|---|---|
| editing | 3 / 2 | +10.3 | not estimable; per set +2.1, +8.9, +20.0, all 3/3 seeds |
| synthesis | 8 / 3 | +4.5 | not estimable; all 8 sets positive, 7 with 3/3 seeds |
| face-swap | 11 / 5 | −0.7 | [−1.5, −0.1], p = .025 (5 clusters: weak) |
| reenactment | 6 / 2 | −1.3 | not estimable; per set −7.7 to +12.8 |
| in the wild | 2 / 2 | −1.9 | not estimable |
| clean (Table 1 / v2) | 6 / 5 or 4 | −0.7 / −1.6 | p = .045 / not estimable |
| leaky (Table 1 / v2) | 24 / 7 or 8 | +2.2 / +2.4 | [−2.3, +9.6] p = .15 / [−1.9, +8.8] p = .11 |

**The paper's "clean −0.7 vs leaky +2.2" contrast is not significant.** The per-set within-set CIs (`hier_v1.md`, §3) show that most individual set effects are clear: synthesis and editing gains, and the InSwapper, SadTalker, Wav2Lip and FOMM losses. Their family means cannot be generalised beyond these sets.

### 3.5 Per-set AUROC uncertainty (item 1.6)

The median width of the per-set 95% CI across detectors is 19.0 AUROC points on HeyGen, 16.2 on DeepFaceLab, 12.5 on WildDeepfake, 11.5 on DFDCP and 9.5 on Celeb-DF (corrected by the re-check: the earlier 16.4 / 11.6 / 9.2 came from a previous run of `scripts/73`). Single-set differences of a few points on these sets are noise. The full table is `phase1/per_set_auroc_ci.csv` (30 sets × 24 detectors).

## 4. Counterfactual, Table 2 (item 1.7)

Pair-min is **pixel-identical** to the original for 17 of 24 methods. On the 7 that changed, Kendall τ is **0.93** and the mean |change| is **1.7** points (paper: 0.97 and 0.5 over all 24). The 128 px and JPEG variants are unchanged (0.86 / 2.3 and 0.88 / 4.0).

Largest single-cell changes over the full 21 × 24 matrix:
- UnivFD linear on MidJourney, −34.7;
- **SBI on StyleGAN3, −34.3** (missing from the paper);
- SBI on StyleCLIP, −25.3;
- L14 A2 and UnivFD linear on CollabDiff, both −22.8.

Re-evaluating the pixel-identical sets moves AUROC by at most 0.06 points. That is the evaluation's own nondeterminism.

## 5. Corrections to the audit itself

- **M8:** confirmed by pixel comparison, with numbers updated (see §4).
- **C7:** strengthened. The fakes of e4e, FOMM, TPSM, UniFace and the synthesis sets are also generated from Celeb-DF videos (`Celeb-real_inversions`, `id<target>_id<source>_<video>`, `Fake_from_Celeb-real_...`), so neither population differs.
- **C3 / M3:** the two-stage bootstrap still gives skewed percentile intervals, because one cluster holds 19 of the 30 sets. BCa with jackknife acceleration was needed. Even then, intervals for anything driven by the clean group (4–5 clusters) are imprecise.

## 6. Manuscript corrections (item 1.8): do not apply until the framing is decided (Phase 5)

| location | current | corrected |
|---|---|---|
| Abstract, (1) | 0.83 (0.74 to 0.89) | 0.83, BCa 95% CI 0.69–0.91 (Table 1 leak) or 0.48–0.90 (grouped probe). State the method. Remove "everywhere". |
| Abstract, (2) | 0.27 (0.03 to 0.63) | 0.27 [−0.17, 0.60] (Table 1 leak) / 0.17 [−0.37, 0.42] (grouped probe): not estimable |
| Abstract, (4) | "+3.5 per +0.1 leak … −2.8" | No interaction survives multiplicity correction. Report as exploratory or remove. |
| Abstract, (5) | "by 5 points or more for 17 … up to 31 points" | "a response of ≥ 5 points for 17 of 24; the largest single AUROC change is 42.1 points" |
| Abstract | "four results" | five, or restructure |
| Abstract / 6.2 / Table 5 | clean −0.7 vs leaky +2.2 | Contrast not significant (p = .15 / .11). Family means for editing, synthesis, reenactment and wild are not estimable across sources; give per-set values with CIs. |
| Table 1 / Section 4 | leak values, "1,000 to 3,000 frames" | Replace with grouped probe values ± CI; 2,000 per class (DeepSpeak 3,000). State that 4 sets straddle 0.70. |
| Table 2 | pair-min 0.97 / 0.5 | 0.93 / 1.7 over the 7 changed methods; say 17 are unchanged |
| Section 5.2 | largest changes −35, −25, −23, −22 | −34.7 (UnivFD/MidJourney), −34.3 (SBI/StyleGAN3), −25.3 (SBI/StyleCLIP), −22.8 (L14 A2/CollabDiff) |
| Section 5.2 | e4e, FOMM, TPSM, UniFace leak from "different real populations" | Same Celeb-DF reals and Celeb-DF-derived fakes: the remaining separability comes from the generator |
| Section 5.3, Table 3 | mixed set-level and cluster CIs | One method (two-stage BCa) and the independent-19 pool |
| Section 5.5, Table 6 | set-level CIs; "17 … 9 both" | Two-stage BCa CIs and Holm p; 5 of 36 survive Holm under either leak version, two pairs in common; the count is sensitive to B and to the units (it was 2 before the Phase 2 DFD regrouping), so rerun with B ≥ 10,000 before quoting it |
| Section 5.6 | "face-free probe rises … to 0.996 to 1.0" | "all-feature probe"; border-only rises to 0.57–0.81 (Celeb-DF) and 0.70–0.94 (DFD); only these two sets probed |
| Section 5.6 | "300 real and 300 fake videos" | 176 / 230 / 300 / 300 real videos (Celeb-DF / DFDCP / DFD / DFDC), 300 fake |
| Section 5.6 | "base source-only AUROC 0.49 to 0.59" | 0.48–0.64 (Table 1, four sets) |
| Section 3 | DFDC 2,267 videos | 2,238 |
| Section 5.8 | 840 fake / 178 real videos | 797 / 173 |
| Section 4 | DeepSpeak per-generator 0.66 … 0.87 | Rerun with the grouped probe (no output file supports these numbers) |
| Section 5.6 | "only SPSL and Meso4 are indifferent" | only SPSL (JPEG −0.0 [−1.0, +1.0]); Meso4 responds weakly but reliably (−0.8 [−1.0, −0.6]) |
| Section 5.6 | no intervals | add the within-set intervals of `phase1/injection_ci.md`; state that they are conditional on the four sets |
| Section 5.7 | "5 originally clean / 16 leaky", no definition | state the split: probe of script 61 on its own sample (`leak_all_before` < 0.70). With Table 1 values the split is 6 / 15 and the numbers change (0.94 → 0.88; SBI − SRM −3.0 → −4.8) |
| Section 5.7 | "our CLIP models, Effort and Forensics Adapter by 0.1 or less" | true for the two L14 models only; the B16 models change by −0.6 to −1.1 (frame), and all CLIP models by −0.7 to −1.6 at video level |
| Section 5.7 | frame level only, no intervals | add video level and intervals: change −0.7 [−4.1, +0.2] (frame) / −0.8 [−1.6, +0.1] (video); pair differences have wide intervals (Forensics Adapter − Effort −5.6 [−15.6, +1.0]) |
| Section 5.8 | "9 clean sets" | 9 with Table 1, 7 with the grouped probe (BlendFace, LivePortrait move to leaky); 6 of 21 intervals contain 0.70 |
| Section 5.8 | "no cluster interval is meaningful and none is claimed" | intervals are possible by resampling identities jointly across sets; give "generators fixed" and "generators resampled" intervals (`phase1/celebdfpp_ci.md`) |
| Section 9 | "at most 13 independent real sources" | 11 |
| Section 9 | "−0.14 to −0.25" | "−0.14 to −0.25 AUROC points" |

## 7. Injection test, Section 5.6 (`phase1/injection_ci.md`)

**Method.** Point estimates are recomputed from the per-crop predictions and agree with `injection_auroc.csv`, except for small known differences:
- by ≤ 3e-5 for detectors whose scores are stored at reduced precision;
- by ≤ 0.0012 for UnivFD kNN, whose predictions were regenerated (all differences are logged in `injection_ci_check.csv`).

Within each set, identities (Celeb-DF, DFD) or source videos (DFDC, DFDCP) are resampled, B = 2000. All variants and detectors use the same draw. **The four sets are held fixed**: the intervals describe test-sample noise for these four sets, not generalisation to other sets.

**Results:**
- **The effects are large relative to sampling noise.**
  - JPEG: 23 of 24 responses survive Holm correction across 48 tests. Holm p reaches its floor of 0.024 (1/B × 48).
  - Downsizing: 21 of 24 responses survive.
- **The direction of the JPEG response splits by detector family.**
  - The six CLIP LayerNorm models read compression as "fake", with responses from +2.8 [+2.1, +3.6] to +8.5 [+7.2, +9.9].
  - 17 detectors read it as "real", from −0.8 to −30.6.
  - Only SPSL has no response (−0.0 [−1.0, +1.0]). Meso4's response is small but its interval excludes 0 (−0.8 [−1.0, −0.6]), so the paper's "SPSL and Meso4 are indifferent" should become "SPSL is indifferent".
- **The paper's summary numbers hold.** Among the 18 detectors with base AUROC ≥ 0.74, the mean |response| is 11.2 [10.7, 11.8] for JPEG against 2.8 [2.7, 3.0] for downsizing.
- **Per set:** the JPEG response is significant within all four sets for 17 detectors and within three for the other 7; for downsizing, 11 detectors in all four sets (`injection_ci_perset.csv`).

What stays open is the scope of the result, not its noise: there are four face-swap/real-video sets and one strong intervention (q40, 112 px). The audit's points about the "face-free probe" wording and the real-video counts are unchanged (§6).

## 8. Leak-controlled re-scoring, Section 5.7 (`phase1/matched_ci.md`)

**Method.**
- **Sets:** the 21 leak-controlled sets of the paper, in 8 source clusters.
- **Checks:** frame-level AUROC reproduces `matched_eval_auroc.csv` exactly. Video level is added.
- **Bootstrap:** two-stage BCa over clusters, then source units, with the matching held fixed.
- **Matching noise:** the matching is re-run with 5 other seeds.

**Finding: the paper's clean/leaky split in Section 5.7 is not the Table 1 split.**
- Table 1 values give 6 clean sets (Celeb-DF, DFDCP, DFDC, DFD, DeepFaceLab, FSGAN), not 5.
- The paper's numbers are reproduced exactly (0.94 / 0.93; SBI − SRM −3.0 / −2.8; Forensics Adapter − Effort −5.6; L14 A1 − A2 −0.9) only with the probe of script 61 on its own sample (`leak_all_before` < 0.70): Celeb-DF, DFDC, DFD, FSGAN, InSwapper.
- That split counts InSwapper as clean (Table 1: 0.742) and DFDCP as leaky (Table 1: 0.504).
- No script or document states this; it was found by searching all 5-set splits. All three splits are now reported.

**Results with intervals** (paper's split; the other two are in the file):

| statistic | frame | video |
|---|---|---|
| mean change, matched − unmatched (22 detectors) | −0.73 [−4.14, +0.24] | −0.84 [−1.64, +0.06] |
| largest \|change\| of any detector | 1.62 [0.64, 2.60] | 1.55 [0.71, 2.07] |
| rank agreement, all 22, unmatched / matched | 0.94 [0.75, 0.98] / 0.93 [0.81, 0.97] | (in file) |
| rank agreement, 9 strongest, unmatched / matched | 0.80 [0.47, 0.95] / 0.83 [0.37, 0.93] | (in file) |
| Forensics Adapter − Effort on leaky sets, unmatched / shift | −5.6 [−15.6, +1.0] / +0.1 [−2.2, +1.3] | |
| L14 A1 − A2 on leaky sets, unmatched / shift | −0.9 [−8.2, +1.8] / +0.1 [−0.9, +1.7] | |
| SBI − SRM on leaky sets, unmatched / shift | −3.0 [−7.4, +3.9] / +0.1 [−1.8, +4.5] | |

**What holds:**
- **Matching does not move the detector comparisons.** Every shift interval contains 0 and is narrow (within about ±2 points, except SBI − SRM up to +4.5). Results from the 5 other matchings stay within a few tenths of a point.
- **Rank agreement stays high under all three splits.** For all 22 detectors it is 0.85–0.94; for the 9 strongest it is 0.77–0.90.

**What needs rewording:**
- **"Changes by at most 1.6 points" is an average over sets.** Individual set × detector cells move by up to 15.8 points (Meso4 on FOMM). 136 of 462 cells have a within-set interval excluding 0.
- **"Our CLIP models … by 0.1 or less" holds only for the two L14 models at frame level.** The B16 models change by −0.6 to −1.1. At video level, all CLIP models change by −0.7 to −1.6.
- **The pair differences themselves have wide intervals across clusters.** Forensics Adapter − Effort is −5.6 [−15.6, +1.0], so their sign is not established; only "matching does not change them" is.

## 9. Celeb-DF++, Section 5.8 (`phase1/celebdfpp_ci.md`)

**Method.**
- **Grouping:** `provenance.py` now reads the Celeb-DF video and identity from Celeb-DF++ fake names (`Celeb-synthesis_<type>_<method>_id30_id16_0008`).
  - Reals and fakes of one person fall in the same group: for example, 29 of 30 fake identities of SimSwap and 26 of 31 of AniTalker also appear among the reals.
  - For reenactment, only the first identity is used. Pairs of identities can therefore fall into different groups. This is a limitation.
- **Probes:** grouped probes were run on all 21 sets.
- **Checks:** frame-level AUROC reproduces `celebdfpp_auroc.csv`; video level is added.
- **Intervals:** the 126 identity groups are resampled once per draw, and that draw is applied to every set. Both interval types (generators held fixed, and generators also resampled within each side of the split) are percentile intervals with B = 2000.

**Leak (grouped probe):**
- **The clean set is smaller and the cut is fragile.** With the grouped probe, 7 sets are clean, against the paper's 9: BlendFace (0.657 → 0.708) and LivePortrait (0.694 → 0.716) move to leaky. 6 of 21 intervals contain 0.70 (BlendFace, EchoMimic, FLOAT, HifiFace, LivePortrait, SimSwap).
- **InSwapper (0.54) and AniTalker (0.57) are not distinguishable from chance** (permutation p 0.35 and 0.14). The 50-permutation floor is p = 0.0196.
- **The leak split is almost the family split.** It agrees with face-swap vs reenactment/talking-face on 19 of 21 sets, under both probes.

**Detector results** (frame level, Table 1 split; video level and the other splits are in the file). Intervals are given as [generators fixed] / [generators resampled]:
- **The paper's numbers reproduce:** L14 A1 0.789, Effort 0.771, Forensics Adapter 0.745 and SBI 0.716 on the clean sets.
- **Gaps (leaky minus clean) with generators fixed are clearly non-zero for most detectors:**
  - SBI −15.6 [−19.1, −12.5];
  - RECCE +14.9 [+11.6, +18.2];
  - SRM +13.3 [+9.6, +16.9];
  - UnivFD linear +16.2 [+12.0, +20.4].
- **With generators resampled the intervals widen a lot.** Effort is −6.7 [−17.6, +4.9] and Forensics Adapter −6.1 [−15.1, +3.7]. SBI stays negative (−15.6 [−30.2, −1.0]); RECCE, SRM and UnivFD stay positive.
- **Rank agreement clean vs leaky is low, but its interval is wide:** 0.18 [−0.05, +0.40] / [−0.16, +0.54]. For the 9 strongest it is 0.47 [−0.10, +0.75] / [−0.25, +0.83].
- **Head-to-head (36 pairs, leaky − clean difference, Holm):** 32 pairs survive with generators fixed but only 13 with generators resampled. Under the grouped probe the counts are 30 and 8. SBI − SRM: −28.9 [−34.0, −23.8] / [−42.6, −15.0].
- **The family split gives the same picture or a stronger one:** rank agreement 0.09; SBI − SRM difference −33.6. In Celeb-DF++ the data cannot separate "leaky" from "reenactment/talking-face". The paper's own limitation paragraph says so; the numbers confirm it.

**Reading.**
- **These conclusions are about these 21 generators.** Section 5.8's detector conclusions hold for them (generators fixed), but they generalise to "face-swap vs reenactment methods" only partly once generators are resampled.
- **The causal attribution to leak is not supported here**, because the leak split and the family split coincide.

## 10. Still open from Phase 1

- **Decide how the paper handles the clean/leaky split (Phase 5).** Three probe variants now give three different splits in Section 5.7 and two in Section 5.8, and many sets straddle 0.70. The results argue for a continuous separability covariate plus family, not a binary cut. Section 5.7 must at least state which probe defines the split.
- **Manuscript edits** (§6) are not applied.
