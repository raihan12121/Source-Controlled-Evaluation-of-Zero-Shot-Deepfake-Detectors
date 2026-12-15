# Audit of draft v5 (2026-12-07)

Checked: `paper/draft_v5.html` (read in full), `paper/latex/draft_v5.tex`, both PDFs, against
`outputs/tables/phase4/*.md`, `paper/PHASE1–8` notes and `paper/references.md`.
Every number in the abstract and Sections 3–7 that can be recomputed from the paper's own tables was recomputed
(set counts, cluster counts, parameter counts, Table 1/2 shares, Table 4/5 means, §7.2–7.3 deltas from Table S1/6).
Most numbers are correct. The problems are listed below, most serious first.

---

## A. Errors and inconsistencies (fix before submission)

### A1. Anonymity contradiction
The paper lists all six authors with emails, "(Corresponding author)" and "(Supervisor)", but the Data and code
section says "the repository link is withheld for anonymous review". If the venue is double-blind, remove the
author block (and the self-identifying GitHub link later); if not, drop "withheld for anonymous review".
"(Supervisor)" is not a standard author-list label in either case.

### A2. "13" vs "14" Celeb-DF++ construction sets
- Abstract and §4.3 ("We therefore speak of construction leakage for the 13 Celeb-DF++ sets above").
- But the §4.3 bullet just above describes "the 12 square-output reenactment and talking-face sets of Celeb-DF++
  and SadTalker and LivePortrait" = **14**, and §6.4/§3.3 also say 14 reenactment sets.
- `PHASE5_RESULTS.md` shows the 13 exclude **AniTalker** (real-vs-fake 0.571, not separable). The paper never says so.
- Fix: write "11 of the 12 square-output sets (all but AniTalker, whose real-vs-fake separability is near chance)
  plus SadTalker and LivePortrait = 13", or just use 14 consistently.

### A3. DF40 control range and e4e JPEG quality
- §4.3: control gives "only 0.62–0.84 for PixArt, SD 2.1, CollabDiff, e4e and StyleCLIP".
- Table 1 shows 0.62, 0.64, 0.80, 0.70, 0.77 → the range is **0.62–0.80**.
- The 0.84 is e4e simulated at JPEG **Q75** (`e1_real_control.md`: 0.836); Table 1 uses e4e at **Q90** (0.704).
- The abstract's "a quarter to two thirds" also relies on the Q75 value (68%); with Table 1's values it is 25–60%.
- Fix: pick one quality (better: estimate the real e4e/StyleCLIP JPEG quality from their quantisation tables) and
  use it in the abstract, §4.3 and Table 1, or report both explicitly.

### A4. Point estimates that lie outside their own confidence intervals
- Table 1: DFDC 0.677 [0.68, 0.72]; also MidJourney/SD 2.1 0.988 [0.99, 0.99], CollabDiff 0.998 [1.00, 1.00].
- Table 2 / E1: SimSwap control 0.645 [0.65, 0.68]; DF40 controls PixArt 0.621 [0.631, 0.655],
  SD 2.1 0.643 [0.655, 0.678], e4e 0.704 [0.715, 0.738], CollabDiff 0.801 [0.804, 0.837].
- Cause (Table 2 note): the CI is a bootstrap of the repeat-averaged *pooled* prediction, while the estimate is the mean of
  per-repeat AUROCs. These are two different statistics. Table 1 has no such note at all.
- A reviewer will flag this. Fix: report the estimate and the CI for the same statistic (either bootstrap the
  per-repeat mean, or report the pooled-prediction AUROC as the estimate), and give CIs to 3 decimals.

### A5. §5.1 overstates the "CLIP reads degradation as fake" pattern
- Text: "Our six CLIP models read degradation as evidence of 'fake': compressing only the fakes raises their AUROC."
- Table 3, downscale ×0.33, fakes only: L14 A1 −3.2, L14 A2 −5.8, B16 A1 (90ep) −1.4 — **negative**. The pattern holds
  for JPEG, not for downscaling, and the fakes-arm JPEG monotonicity is weak for B16 A1 90ep (+0.20) and L14 A1 (+0.70).
- "Compressing only the fakes lowers AUROC by up to 29.8 points (RECCE)": the largest drop in Table 3 is
  **UnivFD-linear −41.2**, a CLIP model. Effort (−8.7) and Forensics Adapter (−8.9) are CLIP-based too.
- So the split is "our six LayerNorm-tuned CLIP models vs. almost everything else", not CLIP vs CNN. Restate it that way
  and restrict the claim to JPEG.

### A6. §5.2, abstract and conclusion: "CNNs but not CLIP-based detectors"
- SBI is a CNN (EfficientNet-B4) but is grouped with "the CLIP-based detectors".
- Table 4: Forensics Adapter +0.55 (p 0.002) and SBI +0.53 (p 0.003) — significant correlations in the
  **opposite** direction. "There is no such pattern" hides this.
- Fix: "for the 13 DeepfakeBench-checkpoint CNNs (incl. Xception) the loss grows with outer-band separability;
  for SBI and Forensics Adapter it shrinks; for our CLIP models there is no relation". Drop "FF++-trained" as the
  distinguishing adjective — all 24 detectors are FF++-trained.

### A7. Contradiction with your own definition of "construction leakage"
- Intro: "leakage only where a construction difference between the classes is demonstrated".
- §4.3 then calls all eight DF40 sets with documented source differences "construction leakage", one sentence after saying that in
  five of them (PixArt, SD 2.1, CollabDiff, e4e, StyleCLIP) "most of the separability is generator evidence".
- Fix: "construction leakage" for the 13 Celeb-DF++ sets + HeyGen, MidJourney, WhichFaceIsReal;
  "construction difference present, separability mostly generator" for the other five.

### A8. §6.2: "the synthesis sets use Celeb-DF-derived sources"
Table S2 puts MidJourney (`df40_MidJourney`) and WhichFaceIsReal (`df40_whichfaceisreal`) in their own clusters, with
their own reals. Name the sets that are Celeb-DF-derived instead of "the synthesis sets". The sentence
"Matching cannot remove all separability, but not because…" is also hard to parse; rewrite it.

### A9. §6.5: "InSwapper and AniTalker are not distinguishable from chance"
AniTalker's CI is [0.51, 0.66], which excludes 0.5. The claim comes from the permutation test (p = 0.14, PHASE1).
Say "by the permutation test (p = 0.35 and 0.14)". UniFace [0.50, 0.69] touches 0.5 and is not mentioned.
The "six intervals contain 0.70" count is also borderline (MobileFaceSwap's upper bound is 0.70 → 6 or 7).

### A10. §4.3: "In AniTalker and EchoMimic the control exceeds the real-vs-fake value"
SadTalker (0.859 vs 0.838, 106%) also exceeds it, as does face-swap InSwapper (196%). List all of them or say "in four sets".

### A11. §6.3 numbers that do not match Table 5
- "The largest change of any detector is 1.55 [0.71, 2.07]": Table 5 gives B16 A2 −1.55 **[−2.53, −0.05]**.
  If [0.71, 2.07] is a CI for the max |change| statistic, say so; otherwise fix it.
- "Matching lowers AUROC … by at most 1.6 points": UnivFD-linear is −1.83 in Table 5. Say "at most 1.6 points among the 22".
- "The ranking agrees … at 0.92 before and 0.92 after matching": §6.1 gives 0.83 for the same idea. Explain that 0.92 is
  for 22 detectors on the 21 matchable sets.

### A12. Sign consistency does not survive identity-held-out folds
§6.3 says "the change is negative for all 24 detectors" and then "the result holds with identity-held-out folds".
In `e2_matched_identity.md` (identity-grouped, frame level) L14 A1 +0.17, L14 A2 +0.31, B16 A1 90ep +0.18, B16 A1 12ep +0.11
are **positive**. The magnitude result holds; the direction result does not. Qualify the sentence. The sign test itself
(24 detectors scored on the same matched samples) is not a valid independence test; consider dropping it.

### A13. Internal labels left in the paper (all three versions)
- Table 1 header: "video-grouped probe **(draft v4)**".
- Table S4: "12 (B/16 pilot, **E6**)".
- Table S2: `ffpp_faceshifter`, `celebdfpp`, cluster ids (`celeba_like`, `df40_MidJourney`, `celebdf_pool`), unexplained
  frame counts "c23 (4093)", and "unknown" source formats for Celeb-DF and DFDC (these can be read with ffprobe).
- Detector names "DFB ucf", "L14 A2 recon", "Xception (DFB-ckpt)" — define once or use proper names.

### A14. Smaller factual and editorial points
- Celeb-DF v2's official test list has 518 videos (178 real, 340 fake); the paper uses 515 (176/339) without saying why.
- §6.5 reports "0.79 … (frame level)", while every other detector number is video-level.
- Table 4: "p 0.000" → "p < 0.001".
- Table 6 note: "reconstruction by each autoencoder at 224 ." (missing unit).
- Table 2 note: "(null 0.51–0.54 everywhere) ." (space before period).
- Table 2: the column "real-vs-fake, same code" is identical to the "separability" column; drop one or explain.
- Abstract: "Reconstruction negatives help on fully generated DF40 sets" — the editing sets (e4e, StyleCLIP,
  CollabDiff) are not fully generated; say "synthesis and editing sets".
- `paper/draft_v5.pdf` (5 Dec 15:52) is older than the HTML/LaTeX/two-column PDF (6 Dec 01:45); regenerate or delete it.

### A15. References
- Chandra et al. 2025: the paper gives "Chandra, Lee, Murtfeldt, Qiu, Karmakar, Tanumihardja", but `references.md`
  (verified 2026-12-04) gives "Chandra, Murtfeldt, Qiu, Karmakar, Lee, Tanumihardja, …". Check the order on arXiv.
- Barrington et al. (DeepSpeak) "(CVPR 2026 Findings)" is not among the verified entries in `references.md`; verify.
- Capsule-Forensics was published at ICASSP 2019; cite the venue, not only arXiv.
- Missing citations: SDXL VAE (Podell et al. 2023, SDXL), propensity-score matching (Rosenbaum & Rubin 1983),
  BCa bootstrap (Efron 1987), Holm (1979), Benjamini–Hochberg (1995), insightface/buffalo_l.
- Worth citing: Stay-Positive (Sundara Rajan & Lee, ICML 2025), already verified in `references.md`.

---

## B. Method and argument: what a reviewer will push on

1. **"Better explained by method family" is not tested.** §6.3 and the conclusion say the low/high differences are
   "better explained by other differences between the sets, such as method family". No analysis compares a family
   model with a separability model. Either fit one (e.g. mixed model on logit-AUROC with family and separability terms,
   compare variance explained, with cluster bootstrap) or soften to "are not explained by the measured statistics".

2. **Your strongest positive result is missing from the abstract.** Within the 14 Celeb-DF++ reenactment sets,
   logit-AUROC rises by +0.41 per +0.1 separability [+0.22, +0.82 with generators resampled], and most of that
   separability is construction (§4.3). That means construction differences raise detector *scores* in that family,
   even though they do not change *rankings*. Say this explicitly: separability predicts AUROC level within a family,
   not the detector order. It also reconciles §6.4 with the "negative" headline.

3. **The "no change" claim needs an equivalence framing.** "−0.84 [−1.64, +0.06]" shows the effect is small, not that it is
   zero. State the smallest effect you would care about (e.g. 2 points) and show the CI lies inside it (TOST). Also say
   that the matched analysis covers only the 21 sets where matching worked (the most separable sets — CollabDiff,
   MidJourney, StyleCLIP, e4e — are excluded) and that a logistic probe still separates 22 of 26 matched sets.

4. **p-values over 30 non-independent sets.** Table 4 correlations and the §5.2 pooled Spearman (p = 0.003) treat the
   30 sets as independent, but 19 share one real pool (11 clusters). Use a cluster permutation or the two-stage
   bootstrap you already have.

5. **Permutation nulls with 50 permutations.** Every set in Table 1 has p = 0.02, the floor. Use ≥ 1,000 permutations
   (cheap for HistGradientBoosting at ≤ 4,000 samples) at least for the sets near 0.5–0.70, so p is informative.

6. **Abstract density.** 247 words and many numbers in one block. Lead with the three findings (most sets separable;
   part is construction, shown by the control; controlling it barely changes scores or rankings), then the detector-side
   results.

7. **One shared crop for all detectors.** Already in Limitations, and §3.3 reports the official-crop rerun; keep both.
   Consider moving the official-crop sentence about SBI on Celeb-DF++ (falls on all 14) into §6.5, where it matters.

8. **Reproducibility details reviewers ask for.** Report how many Celeb-DF/Celeb-DF++ videos were dropped by face detection,
   and the number of frames actually used per set (Table S2 has unit counts but not frames).

---

## C. Checked and correct

- Set counts: 30 sets = 6 + 24 DF40; 24 ≥ 0.70, 16 ≥ 0.85, 6 below; 4 straddling; 19 sets in the Celeb-DF pool; 11 clusters.
- Video counts: DFDC 2,238 (= 815 + 1,423 = parts 254+312+565+584+523), DFDCP 654, DFD 3,431, WildDeepfake 174, DeepSpeak 1,200.
- Trainable parameters 103,169 (L/14) and 40,449 (B/16) match the LayerNorm + head count.
- Table 1 and Table 2 "share" percentages; 17 + 7 DF40 sets in the pair-min copy; 8 DF40 sets with source differences.
- §5.1: 192 = 24 × 4 × 2 cells; 170/162 of 192; 15 of 24 monotone; max both-class drops 9.4 and 11.0 (Effort).
- §5.2: masking mean 2.9, face-only 1.0, our CLIP models 4.4–5.9.
- Table 5: mean over 22 detectors −0.84; 6 of 24 intervals exclude 0.
- §6.4 slopes match `e5_within_family.md` (+0.405 [+0.324, +0.513] [+0.215, +0.816]; 13/6 of 24; face-swap −0.06).
- §7.2–7.3 deltas (+4.5 synthesis, +10.3 editing, −0.7 face-swap, −7.7 to +12.8 reenactment, Table 6 crossed gains,
  A2f vs A2 changes, "about a fifth") all match Table S1/Table 6.
- HTML and LaTeX contain the same numbers; the two-column PDF matches the HTML.
