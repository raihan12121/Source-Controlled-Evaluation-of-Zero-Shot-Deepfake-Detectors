# What Cross-Dataset Deepfake Scores Measure: Source Leakage, a Resolution Counterfactual, and Controlled Tests of Two Training Ideas

> DRAFT v0.2 (2026-10-19), restructured around the audit after the work packages of `docs/Q1_PLAN.md`. Numbers come from files listed in Appendix A. **[PENDING]** marks the one result still training (frequency-matched reconstruction negatives, Section 6.3). Not yet checked by a co-author. Version 1 is kept as `paper/draft.md`.

## Abstract

Zero-shot deepfake detectors are compared by their AUROC on test sets they were not trained on. We ask how much of that AUROC is available without looking at the manipulation at all. Low-level probes that never see the forgery (colour, sharpness, frequency spectrum, compression and a border-only probe with the face masked) separate real from fake with AUROC 0.82 to 1.00 on 11 of 12 DF40 subsets and 0.88 on WildDeepfake, while Celeb-DF, DFDCP, DFD and FF++ stay at 0.48 to 0.55. On several DF40 subsets the leak follows directly from construction: real images of 178x218 px are paired with fakes of 512 or 1024 px, and high-frequency energy alone reaches AUROC 0.92. We build resolution- and compression-matched counterparts of every DF40 subset and re-evaluate nine detectors. Matching does not remove the leak, because many DF40 reals come from other datasets, but it moves individual detector AUROCs by 4.5 to 9.6 points on average and by up to 35 points on single sets, while the ranking of detectors is nearly unchanged (Kendall tau 0.94 to 1.00). With set difficulty controlled by fixed effects, detectors differ in how much they gain on leakier sets: frozen-CLIP probes gain most (+4.3 AUROC points per +0.1 leak) and Forensics Adapter least (-2.3). We then test two training ideas on a strong LayerNorm-tuned CLIP baseline. Nuisance erasure (identity, compression, resolution) appears to help on a reconstruction benchmark, but random-concept and shuffled-identity erasure help equally and the effect vanishes without reconstruction negatives. Reconstruction negatives (three seeds, ViT-L/14) raise AUROC strongly on latent-diffusion subsets (+20.0 on CollabDiff) and leave source-clean sets unchanged; about half of the largest gains disappear under resolution matching, consistent with reconstructions carrying extra high-frequency energy in 83% of pairs. We release the probes, the matching tool and all results.

## 1. Introduction

A deepfake detector trained on FaceForensics++ is typically judged by AUROC on Celeb-DF, DFDC, DF40 and similar sets. Such numbers are only meaningful if real and fake images in each set differ mainly in the manipulation. Sets are often assembled from different sources: real images from one dataset at one resolution, fakes generated at another resolution with another pipeline. A detector can then score well by noticing the difference in construction.

We make four contributions.
1. **A per-set source-only audit** with five groups of low-level probes, including a border-only probe that never sees the face (Section 4).
2. **A counterfactual**: resolution- and compression-matched versions of all twelve DF40 subsets, with nine detectors re-evaluated on them (Section 5). It shows what matching removes, what it cannot remove, how much absolute scores move, and whether rankings move.
3. **A leak-dependence analysis** that separates set difficulty from leak reliance with two-way fixed effects (Section 5.3).
4. **Controlled tests of two training ideas** on a reproduced state-of-the-art recipe: nuisance erasure against meaningless-replacement controls, and reconstruction negatives over three seeds on original and matched sets (Section 6).

We do not propose a new detector and do not claim a new state of the art. Our ViT-L/14 baseline reproduces the published GenD recipe (Celeb-DF video AUROC .940, published .960; DFDC .882, published .871).

## 2. Related work

**Detectors.** UnivFD [Ojha et al., CVPR 2023] uses frozen CLIP features with linear or nearest-neighbour probes. GenD [Yermakov et al., WACV 2026] tunes only LayerNorm parameters of a pre-trained encoder with L2-normalised features and metric learning, and reports that same-source real-fake pairs are needed to avoid shortcuts; our baseline follows it. Effort [Yan et al., ICML 2025] adapts an orthogonal residual subspace; Forensics Adapter [Cui et al., CVPR 2025] adds an adapter that learns blending boundaries; SBI [Shiohara and Yamasaki, CVPR 2022] trains on self-blended images.

**Reconstruction-based training.** Aligned Datasets [Rajan et al., ICLR 2025] create fakes by passing real images through a latent-diffusion autoencoder without denoising; our reconstruction negatives apply their idea to faces, and the idea is theirs. Dual Data Alignment [Chen et al., NeurIPS 2025] observes that such reconstructions remain misaligned with real images in the frequency domain and aligns both pixel and frequency content. Our mechanism analysis (Section 6.2) is consistent with their observation, and our frequency-matched variant (Section 6.3) is a test of it on faces, not a new method.

**Benchmarks and shortcuts.** DeepfakeBench [Yan et al., NeurIPS 2023] and DF40 [Yan et al., NeurIPS 2024] standardise evaluation; DF40 itself warns that a real-fake resolution gap can distort AUROC. Biases in compression and image size have been shown for generated-image datasets [Grommelt et al., ECCV-W 2024; Choi et al., ACM WDC 2025; Sundara Rajan and Lee, ICML 2025], a silence cue for audio-visual deepfake datasets [Smeu et al., CVPR 2025], and a skew of "real" images towards a few old datasets [Keuper and Keuper, 2025]. Closest to us, Pagon et al. [arXiv 2606.26384, June 2026] show that linear probes on frozen self-supervised features approach bespoke detectors on video, image and audio deepfake benchmarks. Their probe sees the content; ours deliberately never sees the forgery, comes with a matched counterfactual, and is used to test training components. **[TO DO before submission: read Pagon et al. and DF40's resolution and super-resolution analyses in full and sharpen this paragraph.]**

**Concept erasure.** LEACE [Belrose et al., NeurIPS 2023] gives a closed-form linear eraser; we use a ridge-shrunk, optionally class-conditional variant.

## 3. Setup

**Training.** FF++ c23 only (official 720/140/140 split). Baseline A1: OpenAI CLIP ViT-L/14 or ViT-B/16, only LayerNorm affine parameters and a linear head trained (103k / 40k parameters), L2-normalised features, fixed logit scale 10, cross-entropy plus alignment (0.1) and uniformity (0.5) losses, half same-source pairs, effective batch 128, 90 epochs. A2 adds SD-1.5-VAE reconstructions of real training faces as fakes (probability 0.2 per slot).

**Detectors evaluated.** Ours: ViT-L/14 A1 and A2 (three seeds each), ViT-B/16 A1. External, from official FF++ checkpoints and run on our crops: Effort, Forensics Adapter, SBI, Xception (DeepfakeBench), and UnivFD-style frozen CLIP with linear and kNN probes trained on FF++.

**Test sets.** Celeb-DF v2, DFDC (2,267 videos), DFDCP (654), DFD, WildDeepfake, FF++ test, FaceShifter, and 12 DF40 subsets (face-swap: DeepFaceLab, SimSwap; reenactment: SadTalker, HeyGen; editing: CollabDiff, StyleCLIP; whole-face synthesis: DiT, StyleGAN-XL, SD 2.1, PixArt, MidJourney, WhichFaceIsReal).

**Metric.** Video-level AUROC from the mean frame probability (frame = video for image sets); 95% CIs by bootstrap over videos; thresholds fixed on FF++ validation.

## 4. Source-only audit

For every set we compute 46 low-level features on the 224x224 crop each detector sees and train one gradient-boosted classifier per feature group, with 5-fold cross-validation grouped by video (`scripts/47_leak_probes.py`, at most 1,000 frames per class).

**Table 1. Source-only AUROC per feature group** (0.5 = no leak; values below 0.5 indicate folds that disagree and should be read as about 0.5).

| set | colour | sharpness | frequency | compression | border only | all |
|---|---|---|---|---|---|---|
| FF++ test | 0.50 | 0.51 | 0.53 | 0.50 | 0.50 | 0.54 |
| Celeb-DF | 0.46 | 0.56 | 0.53 | 0.52 | 0.46 | 0.48 |
| DFDCP | 0.35 | 0.49 | 0.51 | 0.51 | 0.50 | 0.50 |
| DFD | 0.50 | 0.52 | 0.55 | 0.47 | 0.49 | 0.55 |
| DFDC | 0.54 | 0.52 | 0.59 | 0.53 | 0.53 | 0.64 |
| FaceShifter | 0.53 | 0.52 | 0.61 | 0.49 | 0.55 | 0.67 |
| WildDeepfake | 0.84 | 0.67 | 0.70 | 0.55 | 0.79 | 0.88 |
| DF40 DeepFaceLab | 0.22 | 0.65 | 0.67 | 0.56 | 0.44 | 0.69 |
| DF40 SimSwap | 0.79 | 0.64 | 0.62 | 0.54 | 0.77 | 0.84 |
| DF40 SadTalker | 0.77 | 0.69 | 0.79 | 0.64 | 0.79 | 0.82 |
| DF40 HeyGen | 0.55 | 0.61 | 0.92 | 0.54 | 0.88 | 0.90 |
| DF40 DiT | 0.57 | 0.75 | 0.71 | 0.54 | 0.72 | 0.85 |
| DF40 WhichFaceIsReal | 0.73 | 0.76 | 0.79 | 0.62 | 0.78 | 0.86 |
| DF40 StyleGAN-XL | 0.76 | 0.89 | 0.85 | 0.53 | 0.81 | 0.95 |
| DF40 PixArt | 0.91 | 0.89 | 0.87 | 0.60 | 0.95 | 0.98 |
| DF40 SD 2.1 | 0.94 | 0.73 | 0.93 | 0.57 | 0.98 | 0.99 |
| DF40 MidJourney | 0.95 | 0.94 | 0.81 | 0.65 | 0.96 | 0.99 |
| DF40 CollabDiff | 0.86 | 0.85 | 1.00 | 0.67 | 0.98 | 1.00 |
| DF40 StyleCLIP | 0.70 | 0.85 | 1.00 | 0.66 | 0.99 | 1.00 |

The border-only probe, which never sees the face, reaches 0.72 to 0.99 on every leaky DF40 subset and 0.79 on WildDeepfake.

**Where the leak comes from.** Native sizes of real vs fake images: CollabDiff 178x218 vs 512x512, StyleCLIP 178x218 vs 1024x1024, HeyGen 512 vs 256, PixArt 256 vs 1024, MidJourney 256 vs 1024, SD 2.1 256 vs 512; the face-swap, reenactment and DiT/StyleGAN-XL subsets are 256 vs 256. Small reals are enlarged (soft) and large fakes are shrunk (sharp), so frequency energy separates them. Several DF40 subsets also take their real images from other datasets (PixArt and SadTalker use Celeb-DF frames), which no resampling can equalise.

## 5. Counterfactual: matched test sets

### 5.1 Construction
For each DF40 subset we build three matched versions of both classes (`scripts/46_make_matched.py`, `scripts/03_ingest_precropped.py`): **128 px** (every image shrunk to 128 px then enlarged to 224), **pair-min** (every image resampled to the smaller of the two classes' median native sizes, then the same resize to 224), and **pair-min + JPEG 75** (pair-min plus identical JPEG compression).

### 5.2 What matching removes, and what it does not
Matching lowers the frequency leak where it came from resampling (HeyGen 0.92 to 0.64 at 128 px; StyleCLIP 1.00 to 0.93-0.94; CollabDiff 1.00 to 0.88-0.91) but the all-feature leak stays high (CollabDiff 0.94-0.98, PixArt 0.98-0.99, SD 2.1 0.98-0.99, MidJourney 0.98-0.99, StyleGAN-XL 0.90-0.95; Table in `outputs/tables/counterfactual.md`). **Matching is therefore a partial counterfactual**: it removes resolution and compression cues, not population differences.

**Table 2. Mean video AUROC over the 12 DF40 subsets, and rank, per variant.**

| detector | original | 128 px | pair-min | pair-min + JPEG |
|---|---|---|---|---|
| ViT-L/14 A1 (3 seeds) | .786 (3) | .783 (3) | .787 (3) | .763 (3) |
| ViT-L/14 A2 recon (3 seeds) | .827 (1) | .804 (1) | .821 (1) | .795 (1) |
| ViT-B/16 A1 | .725 (5) | .715 (5) | .721 (5) | .707 (4) |
| Effort | .820 (2) | .795 (2) | .819 (2) | .774 (2) |
| Forensics Adapter | .714 (6) | .712 (6) | .714 (6) | .682 (6) |
| SBI | .640 (9) | .606 (8) | .629 (9) | .568 (9) |
| Xception | .673 (7) | .669 (7) | .668 (7) | .644 (7) |
| UnivFD linear | .777 (4) | .760 (4) | .783 (4) | .690 (5) |
| UnivFD kNN | .648 (8) | .605 (9) | .637 (8) | .594 (8) |

Kendall tau between rankings on original and matched sets: 0.94 [0.78, 1.00] (128 px), 1.00 [0.89, 1.00] (pair-min), 0.94 [0.61, 1.00] (pair-min + JPEG); bootstrap over subsets.

**Absolute scores move a lot; rankings do not.** Under pair-min + JPEG the mean absolute change per detector is 4.5 to 9.6 AUROC points. Single subsets swing far more: CollabDiff -8 to -23 for every detector, StyleCLIP -7 to -25, MidJourney -35 (UnivFD linear) and -22 (Effort), and HeyGen +5 to +11 for five of nine detectors but -6 (SBI) and -11 (UnivFD kNN). A single DF40 AUROC therefore depends heavily on how the subset was resampled, while the order of detectors averaged over twelve subsets is robust.

### 5.3 Which detectors profit from the leak
Raw slopes of AUROC on leak are mostly negative with wide intervals, because the leakiest DF40 subsets are also the hardest synthesis sets. To separate difficulty from leak reliance we fit AUROC[d, s] = a_d + b_s + c_d x leak_s over the 17 original sets, with set effects b_s and the ViT-L/14 A1 baseline as reference (`scripts/49_leak_dependence.py`).

**Table 3. Extra AUROC points per +0.1 leak, relative to ViT-L/14 A1** (bootstrap over sets).

| detector | interaction | 95% CI |
|---|---|---|
| UnivFD linear | +4.27 | [+3.11, +6.52] |
| UnivFD kNN | +2.52 | [+0.04, +4.62] |
| ViT-L/14 A2 recon | +1.48 | [+0.42, +3.22] |
| Effort | +0.94 | [-0.33, +2.27] |
| Xception | +1.29 | [-0.53, +4.25] |
| ViT-B/16 A1 | -0.02 | [-0.87, +1.07] |
| SBI | -1.42 | [-4.88, +1.01] |
| Forensics Adapter | -2.28 | [-3.47, -1.13] |

Frozen-feature probes and the reconstruction-trained model gain most where the shortcut is strongest; Forensics Adapter, which models blending boundaries, gains least. Within face-swap sets the detector ranking agrees between the cleaner and leakier halves (Spearman 0.85); within synthesis sets less so (0.63). Over all 17 sets, rank agreement between source-clean and source-leaky sets is 0.55 [0.28, 0.77] (`outputs/tables/T_audit.md`).

## 6. Controlled tests of two training ideas

### 6.1 Nuisance erasure: a null result
ViT-B/16, 12 epochs, three seeds. Erasing identity (8 ArcFace PCA components), compression and resolution from the features raises the reconstruction-benchmark AUROC at 512 px from .577 (A1) to .620-.626, but a random concept of the same size (.616) and shuffled identity values (.626) do the same, erasure without reconstruction negatives does nothing (.575), and reconstruction negatives alone give the same .625. The eraser does remove linearly readable identity (held-out R² +.128 to -.084), so identity leakage is not what limits performance. Erasure costs 2 to 5 points on FaceShifter and DFDC. (Full table in `paper/draft.md`, Section 6.)

### 6.2 Reconstruction negatives over three seeds
ViT-L/14, 90 epochs, A2 minus A1 (mean of three seeds): reconstruction benchmark +4.6 (224 px) and +9.3 (512 px); CollabDiff +20.0, WhichFaceIsReal +18.1, StyleCLIP +8.9, DiT +4.9 (all 3/3 seeds); source-clean sets unchanged on average (+0.2, +0.9, -0.1 by seed); consistent losses on FaceShifter -3.0, WildDeepfake -2.0, HeyGen -2.5, DeepFaceLab -1.8, SadTalker -7.4; Celeb-DF, DFDCP, DFDC change sign across seeds.

**Under matching** the largest gains shrink but survive: CollabDiff +20.0 to +6.8 (128 px), +12.4 (pair-min), +11.8 (pair-min + JPEG), all 3/3 seeds; StyleCLIP +8.9 to +3.7 / +5.0 / +9.2; WhichFaceIsReal +18.1 to +8.4 at 128 px; the HeyGen penalty disappears at 128 px (+1.0).

**Mechanism.** SD-VAE reconstructions have higher relative high-frequency energy than their own real frame in 83% of 400 pairs (larger PNG size in 82%; lower Laplacian variance in 94%). A detector trained on them learns that extra high-frequency energy indicates a fake, which matches the subsets whose fakes are sharper than their reals (CollabDiff, StyleCLIP: frequency-only AUROC 0.92 and 0.90 in that direction). Across all 19 sets the link between this direction and the A2 gain is weak (Pearson 0.46, p = 0.046, driven by those two; Spearman 0.24, n.s.), and WhichFaceIsReal gains without it.

### 6.3 Frequency-matched reconstruction negatives (A2f) **[PENDING]**
A2f keeps each reconstruction's spectrum below 0.25 N and replaces the rest with that of its real frame, so reconstructions and reals carry the same high-frequency content (unit test `tests/test_hf_swap.py`; on 200 FF++ pairs the high-frequency AUROC drops from 0.63 to 0.58). ViT-B/16, 12 epochs, three seeds, evaluated on original and matched sets. Prediction: if the frequency shortcut drives the gains, A2f loses them on CollabDiff and StyleCLIP and loses the HeyGen and SadTalker penalties.

## 7. Supporting analyses (condensed; details in `paper/draft.md`)
- **Training budget:** 90 vs 12 epochs raises FF++ test AUROC (.950 to .973 for ViT-B/16) but not cross-dataset AUROC.
- **Backbone:** under the same recipe OpenAI CLIP ViT-B/16 (Celeb-DF .871) is far ahead of DINOv2 ViT-B/14 (.711) and LAION-2B CLIP ViT-B/16 (.664).
- **Temporal aggregation:** attention and conv heads trained on FF++ validation videos do not beat mean probability.
- **Robustness and calibration (ViT-L/14, three seeds):** Gaussian noise is the most damaging perturbation; A2 has lower ECE on Celeb-DF (.076 vs .137) but at the FF++-validation threshold far more false alarms (Celeb-DF FPR .23 vs .06; WildDeepfake .30 vs .04).
- **Efficiency:** ViT-B/16 492 images/s, ViT-L/14 121 images/s; neither idea adds inference cost.

## 8. Recommendations
1. Report a source-only score per test set, per feature group, next to every detector AUROC (`tools/source_control.py probe`).
2. Report AUROC on a matched copy as well (`tools/source_control.py match`); treat large changes as a warning that the original number measures construction.
3. Summarise clean and leaky sets separately; do not average them.
4. Test any training component against a meaningless-replacement control and over several seeds.

## 9. Limitations
Matching removes resolution and compression cues only; population differences remain, so Section 5 is a partial counterfactual. Training is FF++ only. External detectors run on our crops, one checkpoint each. Nine detectors limit the power of ranking statistics. The reconstruction benchmark is built by us with the same VAE family as the training negatives. The eraser is linear. Leak probes are one family of low-level features; a stronger probe could find more leakage, never less.

## 10. Conclusion
On widely used face-deepfake test sets, much of the real-vs-fake signal sits in how the set was assembled. Removing resolution and compression differences changes single-set AUROCs by many points but leaves detector rankings almost intact; detectors differ in how much they benefit from the leak. Gains credited to training components need controls: nuisance erasure fails them, and part of the benefit of reconstruction negatives is the same resolution shortcut.

## Appendix A. Where every number comes from
Table 1: `outputs/E1_source_only/leak_probes.csv`. Table 2, Kendall tau, matched leak values, reconstruction gains under matching: `outputs/tables/counterfactual.md` (`scripts/48_counterfactual.py`). Table 3 and within-family agreement: `outputs/tables/leak_dependence.md`. Clean vs leaky rank agreement: `outputs/tables/T_audit.md`. Three-seed reconstruction results: `outputs/E0/L14_*/eval/*.json`. Controls: `outputs/E3_pilot/`, `outputs/E5_controls/`. Mechanism statistics: `outputs/tables/hf_shortcut_vs_recon_gain.csv`. Step log: `docs/MASTER_PIPELINE.md`.
