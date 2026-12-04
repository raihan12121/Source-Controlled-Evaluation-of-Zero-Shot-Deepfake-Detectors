# Phase 8: rewrite (draft v5)

Date: 2026-12-04. The rewrite follows `paper/AUDIT_draft_v4.md`, Section D, Phase 8, and the decisions recorded in `PHASE5_RESULTS.md` §1:
- the framing is low-level separability;
- separability is analysed as a continuous covariate, and the 0.70 split is descriptive only;
- the title was chosen by the authors.

**What exists now:**
- **The draft:** `paper/draft_v5.html` is a new file. `draft_v4.html` is unchanged. Nothing is committed.
- **The builder:** `scripts/102_make_draft_v5.py` builds the draft.
  - Every table is generated from its output CSV.
  - Prose numbers are taken from `PHASE1_RESULTS.md` to `PHASE7_RESULTS.md`, re-checked in `RECHECK_PHASE1_4.md`.
  - Rebuild with `py -3.11 scripts/102_make_draft_v5.py`.

## What changed from v4

- **Title, abstract and terminology.** New title. The abstract has 250 words. "Leakage" is used only for sets with a demonstrated construction difference. "Face-free" and "never sees the face" are removed, because the probe's features cover the face.
- **Structure** (audit Section F):
  1. Introduction.
  2. Related work: verified references only, including Pagon et al., Cakiroglu et al. and DF40, described correctly.
  3. Data, detectors and protocol: provenance, the DFDC training-parts fact, crops, official preprocessing, training, metric and inference.
  4. Separability audit with the real-vs-real control (E1).
  5. Detector sensitivity: E3 and E4.
  6. Separability-controlled re-evaluation: rank stability, matched copies, propensity matching with E2, continuous covariate with E5, Celeb-DF++.
  7. Training-component controls, with E6.
  8. Recommendations.
  9. Limitations.
  10. Conclusion.

  Then references and a supplement: AUROC matrix, provenance excerpt, checkpoint hashes, reproducibility settings.
- **Numbers.**
  - All Phase 1 corrections are applied: grouped probe, BCa intervals, counterfactual on changed sets, injection intervals, matched re-scoring at video level, Celeb-DF++ counts.
  - The v4 claims Phase 5 found unsupported are removed: fine-ranking 0.27, detector gains per +0.1 leak, "causally", "much of the signal sits in how the set was assembled".
- **Tables.** Renumbered 1–6 in the main text and S1–S4 in the supplement. The version header is removed.

## Not re-audited, carried over from v4 as the authors' results

- §7.1 nuisance erasure.
- §7.3 frequency-matched reconstruction negatives (A2f).
- The reproduction number "Celeb-DF .940 vs published .960".

## Open [TO DO] items, marked in the draft

1. GenD's DFDC split. Keep the DFDC comparison only if like for like.
2. Rerun head-to-head with B ≥ 10,000 before quoting a Holm count.
3. Dataset terms before release. Also the external checkpoint URLs, and the CLIP ViT-B/16 and SDXL VAE revisions and hashes.
4. The full author list of Cheng et al. 2026.
5. Authors and affiliations.

**Not done:** no co-author has checked the text. A PDF has not been produced; `scripts/make_pdf.py` exists but was not run.
