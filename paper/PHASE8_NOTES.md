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
  3. Methodology (was "Data, detectors and protocol"; renamed 2026-12-05): overview with Figure 1, provenance, the DFDC training-parts fact, crops, official preprocessing, our detectors' architecture (Figure 2) and training, metric and inference.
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

## Follow-up done on 2026-12-04

- **Head-to-head with B = 10,000** (`scripts/73_hier_bootstrap.py --B 10000 --outd outputs/tables/phase8/hier_B10000`; the new `--outd` option keeps the Phase 1 tables untouched). Log: `outputs/phase8_hier_B10000.log`.
  - Point estimates are identical to B = 2,000.
  - Survivors of Holm: **6 of 36 with the grouped probe** (was 5), **3 of 36 with the earlier video-grouped probe** (was 5). Only one pair is in both lists (UnivFD-linear vs SBI).
  - Every grouped-probe survivor has Forensics Adapter or SBI doing relatively better on low-separability sets than a CLIP-LayerNorm model, Effort or UnivFD-linear.
  - Rank agreement (grouped probe): all 24 detectors 0.83 [0.46, 0.90]; independent 19 0.80 [0.60, 0.90]; one per family 0.45 [−0.36, 0.67]. Draft §6.1 now uses these B = 10,000 values; the Phase 1 tables keep the B = 2,000 run.
- **Checkpoint sources and hashes** (PHASE7 §3.4):
  - download sources recorded from each project's README;
  - no project publishes a checksum, and all 13 DeepfakeBench file sizes match the v1.0.1 release;
  - CLIP ViT-B/16 hashed from the Hugging Face cache, matching the published SHA-256;
  - the ViT-L/14 hub file that our models load hashed and added;
  - SDXL VAE revision and published hash recorded, not checked locally.
- **Cheng et al. 2026 full author list** added (8 authors; an earlier note said 9).
- **PDF layout.** Long file paths in Table S3 had made Chrome shrink the whole document; table code now wraps. `paper/draft_v5.pdf` is 20 A4 pages.

## Follow-up done on 2026-12-05

- **Table 2 was missing from the draft.** `scripts/102_make_draft_v5.py` built Table 2 (Celeb-DF++ separability and the real-vs-real control) and §4.3 cites it, but the table was never inserted into the page. It now follows §4.3's results list. The table's values come from the same CSVs as before; nothing in them changed. HTML and PDF rebuilt (still 20 pages).
- **Two-column LaTeX version.** `scripts/103_make_latex_v5.py` converts `paper/draft_v5.html` into `paper/latex/draft_v5.tex` (IEEEtran conference, two columns; wide tables span both columns; the supplement is one column). Only the layout changes: text, numbers and table contents are taken from the HTML. Rebuild with `py -3.11 scripts/102_make_draft_v5.py` then `py -3.11 scripts/103_make_latex_v5.py`. Not compiled locally (no TeX installation); the authors compile it on Overleaf.

- **Methodology section and figures.** Section 3 renamed "Methodology" with an overview paragraph and Figure 1 (study pipeline); §3.4 renamed "Our detectors: architecture and training" with an architecture paragraph and Figure 2. Figures are drawn by `scripts/104_make_figures_v5.py` (SVG for the HTML, PDF for LaTeX). Every detail of Figure 2 was checked against `src/saneclip/models.py`, `engine.py`, `losses.py`, `data/dataset.py`, `scripts/04_make_recon.py` and the saved run configs (`outputs/E0/*/config_resolved.yaml`: `use_eraser: false`, logit scale 10, paired fraction 0.5, reconstruction fraction 0.2). The trainable-parameter counts (103,169 ViT-L/14, 40,449 ViT-B/16, head included) come from `train_log.json` and equal the LayerNorm plus head sizes. New statements in the text: the optimiser (Adam, no weight decay) and gradient clipping at 1.0, both from `engine.py`. The alignment and uniformity losses follow Wang and Isola (ICML 2020) per `losses.py`; that paper is not yet in the reference list.
- Build order: `104_make_figures_v5.py` → `102_make_draft_v5.py` → `103_make_latex_v5.py`. The last one also writes `paper/latex/draft_v5_overleaf.zip` (tex + figures).

- **Both remaining [TO DO]s resolved** (details and sources in `paper/DATASET_TERMS.md`).
  - GenD tests DFDC on 2,500 real and 2,500 fake test videos, while ours are 2,238 training-part videos. The ".882 vs .871" comparison is removed, and §3.1 says our DFDC numbers are not comparable with published ones.
  - Dataset terms were read from official pages. Celeb-DF and WildDeepfake forbid publishing derived data, and the DFDC rules forbid redistribution. The release statement no longer promises per-crop predictions, features or identity manifests; these are now shared only with researchers who have accepted the dataset's terms. A dataset-terms paragraph replaces the [TO DO].
  - Not read: the DeepSpeak v2 licence (Hugging Face gate), the Celeb-DF++ form, the DFDC licence page (offline) and the DFDCP terms.

- **LaTeX hardened against warnings (not compiled; the authors compile on Overleaf).**
  - Removed: `caption`, which IEEEtran reports as unsupported; table and figure titles are now plain text with their HTML numbers. Also removed `enumitem` and `hyperref`, along with the unused labels.
  - Supplement tables with wrapping text now use `xltabular`, so they can break across pages.
  - Underfull-box reports are silenced (`\hbadness`/`\vbadness` 10000) and `\sloppy` is on.
  - Figure PDFs are version 1.4.

- **Pre-submission fixes (2026-12-05, after a full read).**
  - **Citations.** Every dataset, detector and tool is now cited. There are 20 new references, each checked on an official page: CVF BibTeX in the browser, arXiv, PMLR, JMLR, and the FaceForensics ToS (DFD). Venues given only in the authors' arXiv comments are noted as such: F3Net, ECCV 2020; MesoNet, WIFS 2018. Capsule-Forensics is cited as arXiv only. DeepfakeBench and UCF are now Yan et al. 2023a and 2023b. The reference list is now generated in alphabetical order.
  - **Matched re-scoring count corrected.** The −0.84 [−1.64, +0.06] mean and the 1.55 largest change are over **22** detectors: the two UnivFD probes are excluded in `scripts/77_matched_ci.py` (P22). The abstract had said "Re-scoring 24 detectors"; it now says "(22 detectors)", and §6.3 explains the exclusion. No number changed.
  - Recommendation 7 is aligned with the dataset terms.
  - An ethics statement has been added.
  - Internal file and script paths have been removed from the main text and table notes. The external checkpoints table (S3) and public hub IDs keep theirs.
  - Wording fixes:
    - §3.5: "confirmatory" is now "primary comparisons";
    - Table S1 is referenced in §3.3;
    - the stale "needs documentation" note is removed from the S2 caption.
  - The abstract is 247 words.

- **Authors complete (2026-12-05).**
  - Five authors and the supervisor (marked "(Supervisor)"), all at Bangladesh University of Business and Technology, each with an email, are listed in `AUTHORS` in the builder.
  - The LaTeX version uses one IEEE author block per person, three per row.
  - Corresponding author: Muhammad Raihan Molla (mdraihan2328@gmail.com), shown as "(Corresponding author)" under the name.
  - The draft has no [TO DO] left.

## Open [TO DO] items, marked in the draft

1. (done 2026-12-05) GenD's DFDC split: comparison removed.
2. (done 2026-12-05) Dataset terms: see `paper/DATASET_TERMS.md`; four terms documents still unread.
3. Affiliations and corresponding-author email. Authors added on 2026-12-05: Muhammad Raihan Molla, Md. Emam Zafor Saadik, Samia Sultana, Asif Raihan Rafi, Sadia Noor; supervisor Md. Saddam Hossain (shown on a separate line, not as an author).

**Not done:** no co-author has checked the text.

## Audit of draft v5 applied (2026-12-07; see `paper/AUDIT_draft_v5.md`, section A)

- **Intervals now match their estimates (A4).** `scripts/106_ci_same_statistic.py` recomputes the probe and control CIs for the reported statistic (the mean AUROC over 5 repeats) instead of for the AUROC of the repeat-averaged prediction. It reproduced every stored estimate exactly (85 of 85). All estimates now lie inside their CIs. Outputs: `outputs/tables/phase8/ci_same_statistic_{probe,control}.csv`.
  - **Consequence:** among the 30 sets, only **two** CIs now contain 0.70 (SadTalker, DeepFaceLab). DFDC [0.660, 0.694] and FSGAN [0.636, 0.697] no longer do. Celeb-DF++: still six.
- **§6.5 used the old video-grouped split (v1, frame level).** It now uses the identity-grouped probe at video level: best clean 0.85 (L14 A1), RECCE +14.0, SBI −16.4 [−20.4, −12.6], Effort −7.1 [−19.2, +5.4], rank agreement 0.19 [−0.15, 0.63].
- **Text fixes:**
  - 13 of 14 reenactment sets (AniTalker excluded, with the reason).
  - DF40 control range 0.62–0.80 at Q90 (Q75 given as a sensitivity); "a quarter to three fifths".
  - The face-swap control bullet is corrected: the pipeline does reproduce most of the weak signal in four sets.
  - Construction-leakage scope fixed; §5.1 JPEG/downscale direction; §5.2 SBI/Forensics Adapter reversed relation.
  - §6.2 sources; §6.3 max-change CI, 1.8 for UnivFD-linear, sign not robust to identity folds.
  - Celeb-DF 515 of 518 (3 videos with no face ≥ 80 px).
- **Tables:**
  - "(draft v4)", "E6" and the internal detector and cluster ids are removed; Table 2's duplicate column is dropped; "p < 0.001".
  - Table S2 'unknown' formats are explained (ffprobe: Celeb-DF MPEG-4 Part 2).
- **References:**
  - DeepSpeak → CVPR Findings 2026, pp. 1893–1902 (verified on CVF open access).
  - Chandra order per arXiv v4; Capsule-Forensics → ICASSP 2019.
  - Added Podell 2024 (SDXL), Rosenbaum & Rubin 1983, Efron 1987, Holm 1979, Benjamini & Hochberg 1995.
- **Authors:**
  - "(Supervisor)" label removed: revert in `AUTHORS` if wanted.
  - "withheld for anonymous review" removed; add the repository link for submission.
- `paper/draft_v5.pdf` regenerated (Chrome); LaTeX `ü` mapping added.
