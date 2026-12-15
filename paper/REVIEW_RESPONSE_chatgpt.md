# Verification of the ChatGPT review (2026-12-06)

Source: `Review of "Low-Level Separability in Face Deepfake Test Sets…".pdf`, 8 pages, recommending "Major revision".

Every point was checked against the current draft (`paper/draft_v5.html`), the code and the result files.

**Overall finding.** Many points describe a different paper, or an older version without citations. Several statements are factually wrong about our paper. The valid points were fixed. One suggestion (a global test over detectors) revealed a small but consistent effect, which is now reported.

## A. Points that misdescribe the paper (no change needed, or clarified only)

| Review says | What the paper actually does | Action |
|---|---|---|
| The probe is a "simple linear probe" | Gradient-boosted trees (HistGradientBoosting); logistic regression is used only as a check in §6.3 | None |
| The real-vs-real control "splits real videos into pseudo-fake and pseudo-real" halves | Each real video is **re-encoded** with the fakes' pipeline and probed against its own original (paired design) | Pairing now stated explicitly in §4.3 |
| "Many detectors score above 50% on the real-vs-real control" | Detectors were never run on the control; only the probe was | None |
| "The main claim is that detector performance drops on balanced data" | The main claim is the opposite: matching barely changes scores (−0.84 points) or rankings | Now quantified more precisely (see C2) |
| "DF40 is the FF++ DeepFakes subset with 40 identities" | DF40 is a separate benchmark of 40 forgery methods [Yan et al. 2024] | DF40 and Celeb-DF++ defined in §3.1 |
| "46 features vs 30+21 = 51 conditions don't match" | 46 is the number of features per image; 30+21 is the number of test sets. They are unrelated | Feature list added (Table S5) |
| "No multiple-comparison correction" | §3.5 states Holm (primary) and Benjamini–Hochberg (exploratory); unadjusted p-values are labelled | None |
| "Detectors not listed / no citations" | All 24 are listed in §3.3 with citations (added 2026-12-05) | None |
| "Frame-to-video aggregation not described" | §3.5: video AUROC from the mean frame probability | None |
| "Table 3 vs Table IV", "Table 4 when only 3 tables appear" | There are 6 main and 5 supplementary tables, all referenced, numbered consistently in HTML and LaTeX | None |
| "50 repeat splits, 1000 permutations" caption | No such caption exists (we use 5 repeats and 50 permutations) | None |
| "Detectors simply learn to distinguish cameras", "detectors have no forensic understanding" | Neither phrase is in the paper | None |
| "Identity leakage between partitions" | Probe folds are grouped by identity. An ArcFace check finds no training identity in any test set (§3.4). FF++ identity overlap is reported | None |
| "Detectors retrained or off-the-shelf?" | §3.3: external detectors use released FF++ checkpoints; our 6 are trained as in §3.4 | None |
| "Preprocessing fairness" | §3.3 reports each detector's official input size and normalisation, and an official-crop re-run (Phase 3) | None |
| "Scramble the labels to show a classifier would fail" | This is the permutation null (§4.1), already reported | Permutation now described explicitly |

## B. Valid points that were fixed

1. **Feature list and contribution.**
   - The 46 features are now listed with their exact definitions from `scripts/47_leak_probes.py` (new Table S5).
   - §4.2 reports what each group achieves alone, from the existing per-group grouped probe (`leak_probes_v2.csv`): border ≥ 0.70 in 20 sets, frequency 17, sharpness 16, colour 13, compression 2.
   - All 46 together add 0.05 over the best single group.
   - §4.1 now explains why these features were chosen, and that nothing is selected.
2. **Cross-validation and permutation protocol.** §4.1 now states that the classifier is fitted on training folds only, gives the bootstrap B and what it resamples, and says labels are permuted over the CV groups.
3. **Real-vs-real control design.** §4.3 now says it is paired, that copies of a video stay in the same fold, that identity and content are identical across classes, and that the null swaps labels within pairs. (This was in the Table 2 note only.)
4. **Asymmetric intervals.** §3.5 explains that BCa intervals need not be symmetric, and how to read an interval that includes 0.
5. **Dataset definitions.** §3.1 defines DF40 and Celeb-DF++ and how each counts as test sets. Table S2 already gives provenance per set.
6. **Mitigation.** A new first recommendation tells dataset builders to store real and fake data through the same pipeline and document native sizes and formats.
7. **Scope of claims.** The conclusion now states that the findings hold for these benchmarks, this probe and FF++-trained detectors.
8. **Code availability.** The release statement now says the code is released with the paper, with the link withheld for anonymous review. The repository is `github.com/raihan12121/...`; add its link for the camera-ready version.

## C. New result from the review's suggestion

**C2. Global test over detectors for the matched re-scoring.**
- Computed from `outputs/tables/phase1/matched_ci_stats.csv`: the video-AUROC change is **negative for all 24 detectors**. A sign test gives p < 10⁻⁶; this treats detectors as independent, which they are not.
- **6 of 24** per-detector intervals exclude 0 (unadjusted): B16 A1 (90ep), B16 A2, B16 A2f, UnivFD kNN, SRM, RECCE.
- §6.3 now says matching lowers AUROC "slightly but systematically, by at most 1.6 points". The size-based claim ("barely move", rankings unchanged) stands; the direction is now reported honestly.

## D. Not done (out of scope, or would need new data)
- A new external dataset for the audit. The paper already covers 30 sets plus 21 Celeb-DF++ sets from 11 sources.
- Per-feature importance beyond the five groups.
