# Re-check of Phases 1–4 (2026-12-04)

This is an independent re-computation of the headline numbers in `paper/PHASE1_RESULTS.md` to `PHASE4_RESULTS.md`.
- **Method:** `scripts/101_recheck.py` recomputes each number from the lowest-level output available (per-crop predictions, per-cell CSVs, manifests). The code is new and written for this check; it does not call the phase scripts. It then compares each result with the value stated in the report.
- **Outputs:** `outputs/tables/recheck.csv` and the log `outputs/recheck.log`.
- The manuscript was not edited, and nothing is committed.

## Result

- **First pass:** 88 checks, of which 78 agreed.
- **Wrong in my check code (6):** the reports were right.
  - L14 A1's matrix value is the mean over 3 seeds, not seed 0.
  - The counterfactual change is already stored in points.
  - "29 other sets" excludes Celeb-DF++.
  - A tuple formatting difference (2 checks).
  - The caliper labels are strings.
- **Wrong in the reports (4):** corrected now.
- **Final pass:** 89 checks (one added to show both frame/video figures), **89 of 89 agree**.

## Errors found in the reports, and the corrections

| report | stated | correct | cause | effect on conclusions |
|---|---|---|---|---|
| PHASE1 §2 | 17 sets (v2) vs 16 (Table 1) have leak ≥ 0.85 | 16 under both | Stale: written before the Phase 2 DF40 identity fix, which lowered LIA from 0.868 to 0.823 | None; the clean/leaky split (cut 0.70) is unchanged |
| PHASE1 §3.5 | median per-set CI width 16.4 (DeepFaceLab), 11.6 (DFDCP), 9.2 (Celeb-DF) | 16.2, 11.5, 9.5 | Stale: from an earlier run of `scripts/73`; the CSV is the current run | None (differences ≤ 0.3 points) |
| PHASE3 §1, §2.6.3; PHASE1 header | SBI official − harness, mean over the 29 other sets −1.2 | −1.1 (−1.148) | Rounding of rounded per-set values | None |
| PHASE3 §1 (3.2) | "across 30 sets × 24 detectors, video-level AUROC is 2.7 points higher" | 2.7 over the 19 video sets (456 cells); 1.7 over all 720 cells | Wrong denominator in the wording: in the 11 image sets frame = video | None; the source table `phase3/frame_vs_video.md` states it correctly |

## What was checked

**Phase 1 (31 checks):**
- Leak values, v2 and Table 1, for the five sets quoted.
- Clean sets under both versions; counts ≥ 0.70 and ≥ 0.85.
- DFDCP permutation p; the four sets whose CI straddles 0.70.
- One AUROC-matrix cell, recomputed from raw predictions of the three L14 A1 seeds.
- Rank agreement: all 24 detectors (Table 1 and v2) and the paper's top 9.
- All five head-to-head counts for both leak versions.
- Counterfactual: 17 pixel-identical methods, mean |change| 1.7, largest change.
- Injection: 23 of 24 survive Holm; mean |JPEG response| 11.2 over 18 detectors.
- Five per-set CI widths.

**Phase 2 (8 checks):**
- Dropping the file-size feature: mean |change| 0.007 over 53 sets, largest DiT 0.054.
- DFDC: 2,238 videos.
- Celeb-DF test reals: 176. Celeb-DF++ reals: 173. Shared: 173, recomputed from the manifests.

**Phase 3 (19 checks):**
- SBI 0.850 → 0.928; official crop median +2.3 [+0.5, +11.4]; 10 of 16 CIs exclude 0.
- §2.6 means for SBI and non-SBI detectors, over the 29 other sets and Celeb-DF++; SBI range; SBI 6 of 7 up / 14 of 14 down / −29.8.
- Frame vs video: 2.7 / 1.7 and ranking 0.993.
- Matching: 17 of 30 sets with ≥ 10 unbalanced features; caliper 2.2 points; logistic probe 22 of 26.

**Phase 4 (31 checks):**
- E1: DaGAN and AniTalker values, square-set range, null range, file-size effect.
- E2: 572 cells, correlation 0.930, 2.29 / 2.52, τ 0.957.
- E3: all six strongest-dose counts and means; 15 of 24 monotone.
- E4: border and centre means (clean / leaky), set-level −0.29, DFDC −2.4, 13 CNNs and −0.53. Two cells (L14 A1 / DFDC, full and border view) are recomputed from raw predictions with the eval video IDs.
- E6: all 12 differences to A1 and seeds per variant.

## What this check does not cover

- **Bootstrap and permutation results** (CIs, p-values from scripts 72, 73, 76–78, 92, 95, 97) were checked for consistency with their own output tables, not re-sampled. Re-running them independently would take hours.
- **Probe fits and detector scores** were taken as produced; only the aggregation from them was recomputed.
- **E5 slopes** were not refitted.
- **Prose** was checked only where it quotes a number; the reasoning was not re-audited.
- **Known limitations** listed in the reports (E1 CI statistic, DF40 approximation in E1, E4 pool sampling, E6 pilot scale, the open Phase 3 items) are unchanged and still open.
