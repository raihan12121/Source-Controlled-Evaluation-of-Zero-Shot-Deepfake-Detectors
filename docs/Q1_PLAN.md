# Plan to bring the paper to Q1 level

## STATUS (updated 2026-10-26: ALL EXPERIMENTS DONE; see paper/draft_v3.md and outputs/tables/full_audit.md)
Final audit over 24 detectors x 30 sets: coarse ranking robust (Spearman 0.83 clean vs leaky), fine ranking among the 9 strongest not (0.27 [0.03, 0.63]); leak dependence significant for UnivFD, A2 recon, Forensics Adapter; matching leaves rankings intact (tau 0.86-0.97); reconstruction negatives help synthesis/editing, not face-swap/reenactment. Celeb-DF++ and Deepfake-Eval-2024 not obtained.

## OLDER STATUS (2026-10-19)
| work package | status | key result |
|---|---|---|
| WP1 counterfactual | DONE | Matching does not remove the leak (source-only stays 0.68-0.99: DF40 reals come from other datasets). Detector AUROCs move 4.5-9.6 points on average, up to 35 on single sets; rankings stable (Kendall tau 0.94-1.00). **Gate G1: the "rankings change" claim fails; "absolute DF40 scores are unreliable" holds.** |
| WP2 leak probes | DONE | 5 feature groups x 57 set variants; border-only probe (no face) 0.72-0.99 on leaky DF40 sets, 0.79 on WildDeepfake |
| WP3 mechanism | RUNNING | VAE reconstructions carry extra high-frequency energy (83% of pairs). A2f (frequency-matched) ViT-B/16 x3 seeds training. Overlap: Dual Data Alignment (NeurIPS 2025) already reported frequency misalignment of reconstructions. |
| WP4 ranking statistics | DONE | Fixed-effects leak dependence: UnivFD linear +4.3, UnivFD kNN +2.5, A2 recon +1.5, Forensics Adapter -2.3 points per +0.1 leak (CIs exclude 0) |
| WP5 coverage | NEEDS PERMISSION | downloads of extra detector checkpoints and Deepfake-Eval-2024; decision on a second training protocol |
| WP6 release | DONE (tool + template) | tools/source_control.py, docs/RELEASE.md; licence checks still to do |
| WP7 writing | DRAFT v2 DONE | paper/draft_v2.md; A2f section pending |
| WP8 checks | PARTLY | all references verified; Pagon et al. and DF40 resolution analysis still to read in full; co-author recomputation pending |

**Revised outlook.** With G1 negative for ranking changes and the frequency mechanism already reported by Dual Data Alignment, the strongest defensible contributions are: (1) the per-set, per-feature-group source audit with a face-free probe; (2) evidence that single-set DF40/Wild AUROCs swing by many points under matching while rankings hold; (3) the fixed-effects result that detectors differ in leak reliance; (4) the controlled null result for nuisance erasure. This is a solid analysis paper. A Q1 venue is possible but not likely without WP5 (more detectors, a realistic external set, a second training protocol); a strong Q2 journal is the realistic target today.


Prepared 2026-10-18 after re-analysing every result in the project. It covers the honest current position, what a Q1 reviewer will test, the new evidence found while writing this, the competing work, and step-by-step work packages with commands, outputs, success criteria and decision gates.

Nothing here guarantees acceptance. It is the plan most likely to turn the current material into a paper that a Q1 journal would take seriously.

---

## 0. Where the paper stands

**Have (solid):** a from-scratch pipeline; the GenD recipe reproduced (ViT-L/14 Celeb-DF .940 vs .960 published, DFDC .882 vs .871); five external detectors; a source-only score for 21 sets; a controlled null result for nuisance erasure (random and shuffled controls match it); a 3-seed measurement of reconstruction negatives on 21 sets; robustness, calibration, efficiency, temporal-head and backbone studies.

**Missing for Q1:**
1. A causal result. We show sets are leaky; we do not show the leak changes conclusions.
2. A mechanism. We do not say *what* the shortcut is, nor why reconstruction negatives gain where they gain.
3. Scale. 9 detectors and FF++-only training make ranking claims fragile.
4. A reusable artifact (protocol and tool) that other groups would cite.
5. Clear novelty against very recent audits (Section 2).

---

## 1. New evidence found while preparing this plan (2026-10-18)

These change the plan. They come from the manifests and pixel statistics, not from new training.

**1a. The DF40 leak is largely a resolution artifact on several sets.** Native sizes of real vs fake frames:

| set | real | fake | single best leak feature (AUROC) |
|---|---|---|---|
| CollabDiff | 178x218 | 512x512 | high-frequency energy 0.92 (fakes sharper) |
| StyleCLIP | 178x218 | 1024x1024 | high-frequency energy 0.90 (fakes sharper) |
| HeyGen | 512x512 | 256x256 | high-frequency energy 0.90 (fakes blurrier) |
| PixArt | 256x256 | 1024x1024 | colour std 0.83, HF energy 0.81 |
| MidJourney | 256x256 | 1024x1024 | colour mean 0.87 |
| SD 2.1 | 256x256 | 512x512 | colour mean 0.79, HF 0.78 |
| DiT, SimSwap, SadTalker, DeepFaceLab, StyleGAN-XL | 256 | 256 | noise / Laplacian / colour 0.61-0.71 |
| WildDeepfake | 224 | 224 | colour mean 0.71 (fakes brighter) |

The reals of several DF40 sets come from other datasets (PixArt and SadTalker use Celeb-DF frames as reals), so some leak is a population difference that re-encoding cannot remove.

**1b. Resolution matching removes most of the frequency leak.** Our existing `df40m` variant (every image shrunk to 128 px, then enlarged to 224) lowers the high-frequency leak from 0.92 to 0.71 (CollabDiff), 0.90 to 0.58 (StyleCLIP), 0.90 to 0.54 (HeyGen). Colour and noise leaks remain.

**1c. Why reconstruction negatives gain where they gain (partial).** SD-VAE reconstructions have higher relative high-frequency energy than their own real frame in 83% of pairs (and larger PNG size in 82%). A detector trained on them learns "extra high-frequency energy = fake". The two largest gains of reconstruction negatives are on the two sets whose fakes are much sharper than their reals (CollabDiff +20.0, StyleCLIP +8.9); the largest set whose fakes are blurrier (HeyGen) loses (-2.5). Across all 19 sets the link is weak (Pearson 0.46, p = 0.046, driven by those two; Spearman 0.24, n.s.), and WhichFaceIsReal gains +18.1 with no frequency difference. So this explains part of the effect, not all. File: `outputs/tables/hf_shortcut_vs_recon_gain.csv`.

**1d. Counterfactual run started:** all six ViT-L/14 checkpoints evaluated on the resolution-matched `df40m` sets (see Section 4, WP1, gate G1).

---

## 2. Competing and overlapping work (must be cited and positioned)

| work | what it does | how we differ |
|---|---|---|
| Pagon et al., "What Do Deepfake Benchmarks Measure? An Audit Using Frozen Self-Supervised Representations", arXiv 2606.26384 (June 2026) | Linear probe on frozen self-supervised features approaches bespoke detectors on video, image and audio benchmarks; generator difficulty partly explained by Frechet geometry | Their probe sees the content (semantic features); ours never sees the face (low-level statistics), gives a counterfactual (matched re-encoding), and tests training components with controls. **Read the full paper before writing; this is the closest competitor and it is very recent.** |
| Rajan et al., Aligned Datasets, ICLR 2025 | Reconstruction negatives for latent-diffusion image detection | We take their idea to faces, show where it helps and hurts over 21 sets, and give a frequency mechanism and a fix (WP3) |
| Stay-Positive, arXiv 2502.07778 | Spurious real-image features; WEBP and downsizing break detectors | Image domain; we audit face-deepfake sets per set |
| Fake or JPEG?, arXiv 2403.17608; Choi et al. ACM WDC 2025; Dual Data Alignment, NeurIPS 2025 | Compression / size / alignment biases in generated-image datasets | Generated-image datasets, not face deepfakes; no per-set source score or ranking analysis |
| DF40 (NeurIPS 2024) | The benchmark; includes a super-resolution ablation on fakes | Check exactly what their ablation found before claiming the resolution leak is new |
| GenD (WACV 2026) | Our baseline; already says same-source pairing avoids shortcuts | Credit it; our pairing null result follows from it |
| Deepfake-Eval-2024, arXiv 2503.02857 | In-the-wild benchmark (2024 content), large AUC drops for open models | Use as an external, realistic test set (WP5), if the licence allows |

---

## 3. The repositioned paper

**Working title:** *What Cross-Dataset Deepfake Scores Measure: A Source-Controlled Audit, a Resolution Counterfactual, and Controlled Tests of Two Training Ideas.*

**Thesis (one sentence):** On popular face-deepfake test sets a large share of the real-vs-fake signal is in how the set was built (resolution, source population), not in the manipulation; removing it changes detector scores and rankings, and it explains when popular training tricks appear to work.

**Three contributions, in this order:**
1. **Audit + counterfactual.** Per-set source-only scores with several probes; a matched-resolution / matched-encoding version of each leaky set; detector scores and rankings before vs after matching.
2. **Mechanism.** The shortcut is identified (frequency energy from resampling; colour/noise from different real sources), and reconstruction negatives are shown to exploit the frequency part.
3. **Controls for training ideas.** Nuisance erasure: null result vs random and shuffled controls. Reconstruction negatives: per-set gains and losses over three seeds, plus a frequency-matched variant that tests the mechanism (WP3).

Everything else (robustness, calibration, temporal heads, backbones, training budget) goes to a short "supporting analyses" section or the supplement.

---

## 4. Work packages (in order)

### WP1. Counterfactual evaluation on matched sets (about 1 week; highest priority)
1. **Resolution-matched DF40 (already built: `df40m`).** Evaluate every detector on all 12 `df40m` sets: our six ViT-L/14 checkpoints (running now), ViT-B/16, Effort, Forensics Adapter, SBI, Xception, UnivFD.
   - `python scripts/08_evaluate_all.py --ckpt <ckpt>/best.pt --sets $(cat outputs/df40m_sets.txt)` and `scripts/1x_*_eval.py --sets ...` for external detectors.
2. **Second matching scheme, to show the result is not tied to 128 px.** Write `scripts/46_make_matched.py`: for each leaky set, resample BOTH classes to the smaller native resolution of the pair (not a fixed 128), then the same 224 crop; also a JPEG-equalised version (both classes re-encoded at quality 75). Recompute the source-only scores (`scripts/07_source_only_control.py --sets ...`).
3. **Outputs:** table "original vs matched" per set and detector (AUROC change, 95% CI), source-only score before vs after, Kendall tau between detector rankings on original vs matched sets with bootstrap CI.
4. **Gate G1 (decides the paper):**
   - If matching lowers the source-only score substantially AND changes detector AUROCs or ranks beyond seed/bootstrap noise, the audit is causal: continue with the full plan.
   - If matching barely changes detector results, the leak exists but detectors do not use it: the paper becomes "leakage is present but not exploited", which is weaker (Q2). Decide with the supervisor.

### WP2. Robust leak measurement and mechanism (3-4 days)
1. Add probes to `scripts/07_source_only_control.py`: (a) JPEG quantisation-table and file-format features; (b) a small CNN trained on the image with the face region masked out (only background and borders); (c) a radial power-spectrum vector; (d) for comparison with Pagon et al., a linear probe on frozen DINOv2 features. Report all probes per set.
2. Feature attribution per set: permutation importance of the gradient-boosted probe; group features into resolution/frequency, colour, noise, compression.
3. Show the clean/leaky split is stable across probes and across thresholds 0.6/0.7/0.8/0.85/0.9 (already partly done for 0.6-0.9).
4. Output: Figure "what separates real from fake without the face" (stacked bars per set by feature group).

### WP3. Mechanism test for reconstruction negatives, and a possible fix (1-1.5 weeks; the one place a positive method could come from)
1. Measure spectra: radial power spectrum of reals vs SD-VAE reconstructions (training negatives) vs each DF40 fake set; plot.
2. **Frequency-matched reconstruction negatives (A2f):** before using a reconstruction as a negative, equalise its radial spectrum (or apply random matched low-pass to BOTH reals and reconstructions) so the high-frequency difference is gone. Train ViT-B/16 3 seeds (12 epochs, cheap), then ViT-L/14 if promising.
3. Predictions: if the frequency story is right, A2f loses the CollabDiff/StyleCLIP gains and also loses the HeyGen/SadTalker penalties; any remaining gain is a genuine decoder artifact. If A2f keeps the aligned-benchmark gain while removing the face-swap losses, that is a small but real positive method result.
4. Also evaluate A2 and A2f on `df40m` (frequency leak removed) — the cleanest test.

### WP4. Ranking analysis done properly (2-3 days, CPU)
1. Mixed-effects regression: AUROC ~ detector + source_only_score + detector x source_only_score + generator family (random effect per set). The interaction tests whether detectors differ in how much they rely on the leak.
2. Within-family comparisons: face-swap only (SimSwap leaky vs DeepFaceLab, Celeb-DF, DFDCP clean); reenactment only.
3. Bump chart of detector ranks: clean sets, leaky sets, matched sets.
4. Report Kendall tau and Spearman with bootstrap over sets AND over videos.

### WP5. Coverage (1-2 weeks; can overlap with writing)
1. More detectors (target at least 15): DeepfakeBench released checkpoints (check which FF++-trained ones are downloadable: e.g. UCF, SPSL, SRM, F3Net, RECCE, CORE, Capsule, and video detectors such as FTCN or AltFreezing if released); official GenD checkpoints if released (check the authors' GitHub). Evaluate on all original and matched sets with the existing `external_eval.py` harness.
2. One realistic external set: Deepfake-Eval-2024 (GitHub: nuriachandra/Deepfake-Eval-2024). Check licence and access terms first; video subset only.
3. A second training protocol, so the finding is not FF++-specific: train A1 and A2 on DF40's own training split or on FF++ c40 (choose one), ViT-L/14, 1-3 seeds.

### WP6. Release (3-4 days)
1. `source_control/` tool: given any manifest of real/fake images, output the source-only scores per probe, the feature attribution, and a matched variant. One command, documented.
2. Release manifests (paths/IDs only, no redistributed data), checkpoints (trainable parameters only, about 1 MB each), all evaluation JSONs, scripts, and a reporting template ("report AUROC on original and matched sets, plus the source-only score").
3. Licence check for every dataset; no redistribution of faces.

### WP7. Writing (1-1.5 weeks)
1. Restructure to Section 3's three contributions; cut supporting analyses to one page.
2. Figures: (1) overview of the audit; (2) leak per set by feature group; (3) original vs matched AUROC per detector; (4) rank bump chart; (5) erasure controls; (6) reconstruction gains vs frequency shortcut, plus A2f; (7) spectra.
3. Tables: datasets and native resolutions; source-only probes; main results (original and matched); controls; three-seed reconstruction table.
4. Limitations: linear eraser only; FF++-centred training (unless WP5.3 done); population-level leaks not removable by matching; external detectors on our crops.

### WP8. Reviewer-proofing checklist (ongoing)
- Every number traceable to a JSON file; a co-author re-computes the main tables from the files.
- Every reference verified (five are still from memory in `paper/references.md`); read Pagon et al. and DF40's super-resolution ablation in full.
- Statistics: seeds for all trained models, bootstrap CIs, report effect sizes, avoid single-seed claims (we were caught by this twice).
- Ethics and data statement; compute statement (one 8 GB GPU, hours per run).
- State plainly that no new state of the art is claimed.

---

## 5. Timeline and gates

| week | work | gate |
|---|---|---|
| 1 | WP1 (matched evaluation, second matching scheme) + WP2 probes | **G1:** does matching change scores/ranks? |
| 2 | WP3 spectra + A2f on ViT-B/16 (3 seeds) + WP4 | **G2:** does A2f confirm the frequency mechanism? |
| 3 | WP5 detectors + Deepfake-Eval-2024 (if licence OK); A2f on ViT-L/14 if G2 positive | |
| 4 | WP5.3 second training protocol (optional); WP6 release | |
| 5-6 | WP7 writing, WP8 checks, supervisor and co-author review | submit |

GPU estimate: WP1 about 6-10 h of evaluation; WP3 about 6 h (ViT-B/16, 3 seeds) plus about 57 h if ViT-L/14 3 seeds; WP5 about 10-20 h of evaluation plus 20-60 h if a second training protocol is trained.

---

## 6. What to stop doing
- Do not add more backbones, temporal heads or erasure variants; they do not serve the thesis.
- Do not claim the reconstruction or erasure ideas as our method.
- Do not report single-seed differences below about 1 point.

## 7. Risks
- **G1 negative** (matching does not change results): the paper falls to Q2; still publishable as an audit.
- **Pagon et al. or DF40 already cover the resolution finding:** read both before WP7; position as complementary (non-semantic probe, counterfactual, training-idea controls).
- **Background jobs dying** when the app reconnects (four times so far): check progress often and restart; training resumes from the last epoch.
- **Memory pressure** (Windows commit limit fell to about 31 GB): use 2 workers and batch 32 for analysis scripts.

## 8. Target venues (check scope and current impact before choosing)
IEEE Transactions on Information Forensics and Security; IEEE Transactions on Circuits and Systems for Video Technology; Pattern Recognition; Computer Vision and Image Understanding. A benchmark/analysis framing fits TIFS and Pattern Recognition best. Confirm each journal's current quartile in the index your institution uses.
