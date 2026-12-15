# What Cross-Dataset Deepfake Scores Measure: Source Leakage in 30 Test Sets, a Resolution Counterfactual, and Controlled Tests of Two Training Ideas

> DRAFT v3 (2026-10-26). Replaces v2: all statistics are recomputed on the final audit (24 detectors, 30 test sets; `outputs/tables/full_audit.md`), and several v2 statements are revised (Section 5.3 and Section 9 say which). Not yet checked by a co-author. Earlier versions: `paper/draft.md`, `paper/draft_v2.md`.

## Abstract

Zero-shot deepfake detectors are compared by their AUROC on test sets they were not trained on. We ask how much of that AUROC can be reached without looking at the manipulation. For 30 test sets (Celeb-DF, DFDCP, DFDC, DFD, WildDeepfake, a DeepSpeak v2 subset and 24 DF40 methods) we train classifiers on low-level image statistics (colour, sharpness, frequency spectrum, compression, and a border-only probe that never sees the face) and find that 24 of 30 sets can be separated at AUROC 0.70 or higher and 16 at 0.85 or higher; only Celeb-DF, DFDCP, DFDC, DFD, DF40-DeepFaceLab and DF40-FSGAN stay below 0.70. On several DF40 subsets the cause is visible in the construction: 178x218 real images are paired with 512 or 1,024 px fakes. We then re-evaluate 24 detectors (our own CLIP baselines, Effort, Forensics Adapter, SBI, UnivFD, Xception and 12 DeepfakeBench models) and obtain four results. (1) The coarse ranking is robust: rank agreement between clean and leaky sets is 0.83 (95% CI 0.74 to 0.89), because CLIP-based detectors beat CNN detectors everywhere. (2) The fine ranking is not: among the nine strongest detectors the agreement falls to 0.27 (0.03 to 0.63). (3) Resolution- and compression-matched versions of every DF40 set leave rankings intact (Kendall tau 0.86 to 0.97) but cannot remove the leak, because many fakes come from different real sources; single-set AUROCs move by up to 35 points. (4) With set difficulty controlled, detectors differ in how much they gain on leakier sets: frozen-CLIP linear probes +3.5 AUROC points per +0.1 leak, Forensics Adapter -2.8. (5) An intervention on four clean sets shows the dependence causally: compressing only the reals or only the fakes (JPEG quality 40) shifts AUROC by 5 points or more for 17 of the 24 detectors and by up to 31 points; 16 detectors read compression as a cue for "real" (their AUROC falls when only the fakes are compressed), whereas our six CLIP LayerNorm models read it as a cue for "fake"; shrinking one class to 112 px moves AUROC far less (2.8 points on average). We also test two training ideas on a reproduced CLIP baseline. Nuisance erasure (identity, compression, resolution) shows an apparent gain that random-concept and shuffled-identity erasure reproduce, so erasure is not its cause. Reconstruction negatives help on synthesis and editing sets (mean +4.5 and +10.3 AUROC points over 8 and 3 sets, ViT-L/14, three seeds), do not help on face-swap (-0.7, 11 sets) and reenactment sets (-1.3, 6 sets), and cost 2 points on WildDeepfake; a frequency-matched variant removes only about a fifth of the largest gains. We release the probes, the matching tool, all per-set results and the checkpoints.

## 1. Introduction

A deepfake detector trained on FaceForensics++ is typically judged by AUROC on Celeb-DF, DFDC, DF40 and similar sets. Such numbers are meaningful only if real and fake images differ mainly in the manipulation. Test sets are often assembled from different sources: real images from one dataset at one resolution, fakes generated at another resolution by another pipeline. A detector, or a trivial classifier, can then score well by noticing how the set was built.

Contributions:
1. **A per-set audit with a face-free probe** over 30 test sets and five feature groups (Section 4).
2. **A matched counterfactual** for all 24 DF40 methods (Section 5.2) and a statistical separation of set difficulty from leak reliance (Section 5.4).
3. **An intervention test** that degrades only one class of clean sets and measures how each detector reacts (Section 5.6).
4. **A rank-stability analysis** over 24 detectors that separates the robust coarse order from the fragile fine order (Section 5.3), with the specific pairs of detectors whose winner changes (Section 5.5).
5. **Controlled tests of two training ideas**, nuisance erasure and reconstruction negatives, with random and shuffled controls, three seeds, and results per set family (Section 6).

We do not propose a new detector and do not claim a new state of the art. Our ViT-L/14 baseline reproduces the published GenD recipe (Celeb-DF video AUROC .940, published .960; DFDC .882, published .871).

## 2. Related work

**Detectors.** UnivFD [Ojha et al., CVPR 2023] uses frozen CLIP features with linear or nearest-neighbour probes. GenD [Yermakov et al., WACV 2026] tunes only LayerNorm parameters of a pre-trained encoder with L2-normalised features and metric learning, and reports that same-source real-fake pairs are needed to avoid shortcuts; our baseline follows it. Effort [Yan et al., ICML 2025] adapts an orthogonal residual subspace; Forensics Adapter [Cui et al., CVPR 2025] adds an adapter that learns blending boundaries; SBI [Shiohara and Yamasaki, CVPR 2022] trains on self-blended images.

**Reconstruction-based training.** Aligned Datasets [Rajan et al., ICLR 2025] create fakes by passing real images through a latent-diffusion autoencoder without denoising; our reconstruction negatives apply their idea to faces, and the idea is theirs. Dual Data Alignment [Chen et al., NeurIPS 2025] observes that such reconstructions remain misaligned with real images in the frequency domain and aligns both pixel and frequency content. Our frequency-matched variant (Section 6.3) is a test of their observation on faces, not a new method.

**Benchmarks and shortcuts.** DeepfakeBench [Yan et al., NeurIPS 2023] and DF40 [Yan et al., NeurIPS 2024] standardise evaluation; DF40 itself warns that a real-fake resolution gap can distort AUROC. Biases in compression and image size have been shown for generated-image datasets [Grommelt et al., ECCV-W 2024; Choi et al., ACM WDC 2025; Sundara Rajan and Lee, ICML 2025], a silence cue for audio-visual deepfake datasets [Smeu et al., CVPR 2025], and a skew of "real" images towards a few old datasets [Keuper and Keuper, 2025]. Closest to us, Pagon et al. [arXiv 2606.26384, June 2026] show that linear probes on frozen self-supervised features approach bespoke detectors on video, image and audio deepfake benchmarks. Their probe sees the content; ours deliberately never sees the forgery, comes with a matched counterfactual, covers face-deepfake sets per feature group, and is used to test training components. **[TO DO before submission: read Pagon et al. and DF40's resolution analyses in full and sharpen this paragraph.]**

**Concept erasure.** LEACE [Belrose et al., NeurIPS 2023] gives a closed-form linear eraser; we use a ridge-shrunk, optionally class-conditional variant.

## 3. Setup

**Training.** FF++ c23 only (official 720/140/140 split). Baseline A1: OpenAI CLIP ViT-L/14 or ViT-B/16, only LayerNorm affine parameters and a linear head trained (103k / 40k parameters), L2-normalised features, fixed logit scale 10, cross-entropy plus alignment (0.1) and uniformity (0.5) losses, half same-source pairs, effective batch 128. A2 adds SD-1.5-VAE reconstructions of real training faces as fakes (probability 0.2 per slot). A2f replaces the high frequencies of each reconstruction by those of its real frame (Section 6.3).

**Detectors (24).** Ours: ViT-L/14 A1 and A2 (90 epochs, three seeds each), ViT-B/16 A1 (90 epochs), ViT-B/16 A1, A2 and A2f (12 epochs, three seeds each). External, official FF++ checkpoints run on our crops: Effort, Forensics Adapter, SBI, Xception, UnivFD-style frozen CLIP with linear and kNN probes trained on FF++, and 12 DeepfakeBench detectors (UCF, SRM, SPSL, F3Net, CORE, RECCE, EfficientNet-B4, Capsule, FFD, CNN-Aug, Meso4, Meso4-Inception). Our own variants are not independent detectors; Section 5.3 reports results with and without them.

**Test sets (30).** Celeb-DF v2, DFDC (2,267 videos), DFDCP (654), DFD, WildDeepfake, a DeepSpeak v2 subset (test identities only: 1,200 videos, 100 fakes from each of six generators plus 600 reals, read from the remote archives), and 24 of the 40 DF40 methods in their Celeb-DF domain. DF40 also gives three matched versions per method (Section 5.2). A reconstruction benchmark of 3,000 FFHQ faces and their SDXL-VAE reconstructions is reported separately.

**Metric.** Video-level AUROC from the mean frame probability (frame = video for image sets); bootstrap CIs over videos; operating thresholds fixed on FF++ validation.

## 4. Source-only audit

For every set we compute 46 low-level features on the 224x224 crop each detector sees and train one gradient-boosted classifier per feature group, with 5-fold cross-validation grouped by video (`scripts/47_leak_probes.py`, at most 1,000 to 3,000 frames per class).

**Table 1. Source-only AUROC per feature group.** 0.5 = no leak; values clearly below 0.5 mean the folds disagree and are read as about 0.5.

| set | colour | sharpness | frequency | compression | border only | all |
|---|---|---|---|---|---|---|
| FF++ test | 0.50 | 0.51 | 0.53 | 0.50 | 0.50 | 0.54 |
| Celeb-DF | 0.46 | 0.56 | 0.53 | 0.52 | 0.46 | 0.48 |
| DFDCP | 0.35 | 0.49 | 0.51 | 0.51 | 0.50 | 0.50 |
| DFD | 0.50 | 0.52 | 0.55 | 0.47 | 0.49 | 0.55 |
| DFDC | 0.54 | 0.52 | 0.59 | 0.53 | 0.53 | 0.64 |
| FaceShifter | 0.53 | 0.52 | 0.61 | 0.49 | 0.55 | 0.67 |
| WildDeepfake | 0.84 | 0.67 | 0.70 | 0.55 | 0.79 | 0.88 |
| DeepSpeak v2 (subset) | 0.62 | 0.71 | 0.79 | 0.58 | 0.80 | 0.88 |
| DF40 deepfacelab | 0.22 | 0.65 | 0.67 | 0.56 | 0.44 | 0.69 |
| DF40 fsgan | 0.62 | 0.56 | 0.63 | 0.50 | 0.60 | 0.69 |
| DF40 inswap | 0.68 | 0.58 | 0.61 | 0.54 | 0.64 | 0.74 |
| DF40 facedancer | 0.69 | 0.66 | 0.70 | 0.51 | 0.71 | 0.82 |
| DF40 simswap | 0.79 | 0.64 | 0.62 | 0.54 | 0.77 | 0.84 |
| DF40 blendface | 0.79 | 0.63 | 0.67 | 0.56 | 0.77 | 0.84 |
| DF40 uniface | 0.86 | 0.71 | 0.79 | 0.60 | 0.81 | 0.91 |
| DF40 sadtalker | 0.77 | 0.69 | 0.79 | 0.64 | 0.79 | 0.82 |
| DF40 lia | 0.68 | 0.65 | 0.74 | 0.52 | 0.72 | 0.83 |
| DF40 wav2lip | 0.81 | 0.67 | 0.69 | 0.55 | 0.78 | 0.85 |
| DF40 heygen | 0.55 | 0.61 | 0.92 | 0.54 | 0.88 | 0.90 |
| DF40 tpsm | 0.70 | 0.83 | 0.82 | 0.82 | 0.90 | 0.94 |
| DF40 fomm | 0.72 | 0.91 | 0.93 | 0.82 | 0.89 | 0.96 |
| DF40 DiT | 0.57 | 0.75 | 0.71 | 0.54 | 0.72 | 0.85 |
| DF40 whichfaceisreal | 0.73 | 0.76 | 0.79 | 0.62 | 0.78 | 0.86 |
| DF40 SiT | 0.53 | 0.72 | 0.75 | 0.55 | 0.77 | 0.88 |
| DF40 StyleGANXL | 0.76 | 0.89 | 0.85 | 0.53 | 0.81 | 0.95 |
| DF40 StyleGAN3 | 0.74 | 0.87 | 0.86 | 0.60 | 0.75 | 0.96 |
| DF40 pixart | 0.91 | 0.89 | 0.87 | 0.60 | 0.95 | 0.98 |
| DF40 MidJourney | 0.95 | 0.94 | 0.81 | 0.65 | 0.96 | 0.99 |
| DF40 sd2.1 | 0.94 | 0.73 | 0.93 | 0.57 | 0.98 | 0.99 |
| DF40 CollabDiff | 0.86 | 0.85 | 1.00 | 0.67 | 0.98 | 1.00 |
| DF40 styleclip | 0.70 | 0.85 | 1.00 | 0.66 | 0.99 | 1.00 |
| DF40 e4e | 0.64 | 0.83 | 0.96 | 0.56 | 0.98 | 1.00 |

Twenty-four of the 30 sets reach 0.70 or higher with all features, and the border-only probe, which never sees the face, reaches 0.70 or higher on 21 of the 24 DF40 sets (all except DeepFaceLab, FSGAN and InSwapper; Table 1). DeepSpeak, although every fake is generated from the same people and recordings as a real video, is not clean (0.88): real videos are 640x480 or 1280x720 while HelloMeme and MEMO output 512x512 (per generator: FaceFusion 0.66, Diff2Lip 0.75, HelloMeme 0.82, LivePortrait 0.83, LatentSync 0.86, MEMO 0.87).

**Where the leak comes from.** Native sizes of real vs fake images: CollabDiff 178x218 vs 512x512, StyleCLIP 178x218 vs 1024x1024, HeyGen 512 vs 256, PixArt 256 vs 1024, MidJourney 256 vs 1024, SD 2.1 256 vs 512; most face-swap, reenactment and DiT/StyleGAN subsets are 256 vs 256. Small reals are enlarged (soft) and large fakes shrunk (sharp), so frequency energy separates them. Many DF40 subsets also take their real images from other datasets (for example Celeb-DF frames), which no resampling can equalise.

## 5. Re-evaluating detectors

### 5.1 Reproduction
Our ViT-L/14 (A1) reaches video AUROC .940 on Celeb-DF and .882 on DFDC (three seeds), against published GenD .960 and .871. Per-set results for all 24 detectors are in `outputs/tables/full_audit_auroc.csv`; the strongest detectors by mean AUROC over the 30 sets are ViT-L/14 A2 (.849), Effort (.833), ViT-L/14 A1 (.833), then ViT-B/16 variants (.76 to .78), Forensics Adapter (.768) and UnivFD linear (.766); the CNN-based DeepfakeBench detectors range from .53 (Meso4) to .70 (SRM).

### 5.2 Counterfactual: matched test sets
For each DF40 method we build three matched versions of both classes (`scripts/46_make_matched.py`, `scripts/03_ingest_precropped.py`): **128 px** (both classes shrunk to 128 px, then enlarged to 224), **pair-min** (both resampled to the smaller of the two classes' median native sizes, then to 224) and **pair-min + JPEG 75** (pair-min plus identical compression). Matching lowers the frequency leak where it came from resampling (HeyGen 0.92 to 0.64; StyleCLIP 1.00 to 0.93; SiT 0.88 to 0.72 with JPEG; StyleGAN3 0.96 to 0.85) but not the leak from different real populations (e4e stays 0.96 to 1.00, FOMM 0.95 to 0.96, TPSM 0.91 to 0.94, UniFace 0.90 to 0.91). **Matching is a partial counterfactual: it removes resolution and compression cues only.**

**Table 2. Effect of matching on 21 detectors over the 24 DF40 methods.**

| matched version | Kendall tau of detector ranking vs original | mean absolute AUROC change per detector (points) |
|---|---|---|
| 128 px | 0.86 | 2.3 |
| pair-min | 0.97 | 0.5 |
| pair-min + JPEG 75 | 0.88 | 4.0 |

Average scores move by a few points and the ranking is nearly preserved, but single sets move far more: the largest single-set changes are -35 AUROC points (UnivFD linear on MidJourney), -25 (SBI on StyleCLIP), -23 (ViT-L/14 A2 on CollabDiff) and -22 (Effort on MidJourney).

### 5.3 Rank stability: coarse order robust, fine order not
**Table 3. Rank agreement between source-clean and source-leaky sets** (Spearman correlation of detector mean AUROC; bootstrap over sets; cut = source-only AUROC).

| detector pool | cut | clean / leaky sets | Spearman | 95% CI |
|---|---|---|---|---|
| all 24 detectors | 0.7 | 6 / 24 | 0.83 | [0.74, 0.89] |
| all 24 detectors | 0.85 | 14 / 16 | 0.85 | [0.71, 0.92] |
| the 9 strongest detectors (mean AUROC >= .74) | 0.7 | 6 / 24 | 0.27 | [0.03, 0.63] |
| the 9 strongest detectors | 0.85 | 14 / 16 | 0.40 | [0.15, 0.67] |

Over all detectors the order is stable because CLIP-based detectors (mean AUROC .76 to .85) beat the older CNN detectors (.53 to .70) on clean and leaky sets alike. Among the strongest detectors, who wins depends on the set type. **This is a statement about the fine ranking only, and it must be read with care:** the nine strongest include six of our own training variants, whose differences are comparable to seed noise (about 1 point), so part of the low agreement is noise between near-identical models. Within families the cleaner and leakier halves agree for face-swap sets (Spearman 0.82, 11 sets), less for synthesis sets (0.66, 8) and little for reenactment sets (0.31, 6).

*Revision note.* v2 reported 0.55 [0.28, 0.77] for nine detectors on 17 sets and described the rankings as "moderately unstable". With 24 detectors on 30 sets the overall agreement is 0.83, and the instability is confined to the strongest detectors.

### 5.4 Which detectors profit from the leak
We fit AUROC[d, s] = a_d + b_s + c_d x leak_s over the 30 sets with set effects b_s and ViT-L/14 A1 as reference (`scripts/52_full_audit.py`), bootstrap over sets.

**Table 4. Extra AUROC points per +0.1 leak relative to ViT-L/14 A1** (only detectors whose interval excludes 0; the other 18 detectors' intervals include 0).

| detector | interaction | 95% CI |
|---|---|---|
| UnivFD linear | +3.48 | [+2.29, +5.41] |
| UnivFD kNN | +2.21 | [+0.59, +3.72] |
| ViT-L/14 A2 (reconstruction negatives) | +1.42 | [+0.49, +2.96] |
| Forensics Adapter | -2.75 | [-4.24, -1.41] |

Frozen-feature probes and the reconstruction-trained model gain most where the shortcut is strongest; Forensics Adapter, which models blending boundaries, gains least.

### 5.5 Claims that flip between clean and leaky sets
For every pair of independent strong detectors we compare the mean AUROC difference on the 6 source-clean sets (leak < 0.7) with that on the 24 leaky sets, and bootstrap the difference of the two over sets (`scripts/56_head_to_head.py`, `outputs/tables/head_to_head.md`). Of 36 pairs, 12 change sign, 21 have a clean-minus-leaky difference whose interval excludes 0, and 10 do both. The most important ones:

**Table 6. Pairs whose winner depends on the type of test set** (mean AUROC points, A - B).

| A | B | A - B on clean sets (A wins) | A - B on leaky sets (A wins) | clean minus leaky [95% CI] |
|---|---|---|---|---|
| Forensics Adapter | UnivFD linear | +15.6 (6/6) | -3.6 (11/24) | +19.2 [+14.5, +23.8] |
| Effort | Forensics Adapter | -1.6 (2/6) | +8.4 (20/24) | -10.1 [-14.0, -6.4] |
| SBI | DFB SRM | +5.7 (4/6) | -4.7 (9/24) | +10.4 [+2.3, +18.9] |
| ViT-L/14 A1 | ViT-L/14 A2 (reconstruction) | +0.7 (5/6) | -2.2 (8/24) | +2.8 [+0.2, +5.7] |

So a frozen-CLIP linear probe looks better than Forensics Adapter on leaky sets and far worse on clean ones; Forensics Adapter looks worse than Effort on leaky sets and about equal on clean ones; and the reconstruction idea looks like an improvement on leaky sets but not on clean ones. **Family is not the only explanation:** restricting to face-swap sets (7 clean, 4 leaky, cut 0.75), three of the pairs keep a sign change or a significant gap: Effort vs Forensics Adapter -1.4 vs +7.9 [-12.2, -6.4], ViT-L/14 A2 vs Forensics Adapter -1.0 vs +9.7 [-14.1, -7.6], and ViT-L/14 A1 vs A2 +1.6 vs -0.8 [+0.3, +4.9]; the Forensics Adapter vs UnivFD gap shrinks from +15.6 to +14.1 on clean and from -3.6 to +5.4 on leaky face-swap sets and no longer changes sign. The clean group is small (6 sets, all older face-swap generators), so these are results about that group, not about detectors in general.

### 5.6 Intervention: degrading only one class of a clean set
The statistical link in Section 5.4 could be confounded by anything that differs between leaky and clean sets. To test the dependence directly we take the four sets with the smallest leak (Celeb-DF, DFDCP, DFD, DFDC; base source-only AUROC 0.49 to 0.59), fix a video-level subsample (300 real and 300 fake videos, up to 8 frames each) and create four variants in which only one class is degraded: **real_down** or **fake_down** (shrunk to 112 px and enlarged back to 224) and **real_jpeg** or **fake_jpeg** (JPEG quality 40) (`scripts/55_inject_leak.py`). Labels, videos and frames are identical across variants; the face-free probe rises from 0.49 to 0.59 to 0.996 to 1.0, so the intervention creates a strong leak. For each detector we report the change in mean AUROC, and a *response* = (fake_x - real_x) / 2 for each intervention: positive when lower quality is read as "fake", negative when it is read as "real" (`scripts/57_injection_analysis.py`, `outputs/tables/injection.md`).

**Table 7. Intervention response (AUROC points) for selected detectors; all 24 are in `outputs/tables/injection.md`.**

| detector | base AUROC | only reals JPEG | only fakes JPEG | response to JPEG | response to downsizing |
|---|---|---|---|---|---|
| ViT-L/14 A1 | .908 | -5.0 | +0.6 | +2.8 | -2.2 |
| ViT-L/14 A2 (reconstruction) | .908 | -8.8 | +2.9 | +5.8 | -2.1 |
| ViT-B/16 A1 (12 ep) | .846 | -12.2 | +3.5 | +7.8 | -0.3 |
| Effort | .888 | -0.7 | -9.0 | -4.1 | +0.8 |
| Forensics Adapter | .915 | +1.9 | -8.4 | -5.1 | -1.3 |
| SBI | .824 | +2.8 | -8.6 | -5.7 | +0.2 |
| Xception (DeepfakeBench) | .770 | +12.3 | -26.2 | -19.2 | -3.5 |
| DeepfakeBench RECCE | .750 | +16.1 | -32.7 | -24.4 | -0.8 |
| UnivFD linear | .747 | +19.1 | -42.1 | -30.6 | +13.0 |

**Three findings.** (1) **Compression is a strong shortcut and resolution a weak one.** Compressing only one class changes AUROC by 5 points or more for 17 of the 24 detectors, with the same sign in all four sets for 15 detector-intervention pairs; among the 18 detectors with clean-set AUROC of at least 0.74 the mean absolute response is 11.2 points to JPEG against 2.8 to downsizing. (2) **The direction depends on the detector family.** 16 detectors read compression as a cue for "real" (their AUROC falls when only the fakes are compressed): Effort, Forensics Adapter, SBI, both UnivFD probes, Xception and ten of the DeepfakeBench models (UCF, SRM, F3Net, CORE, RECCE, EfficientNet-B4, Capsule, FFD, CNN-Aug, Meso4-Inception); only SPSL and Meso4 are indifferent. Our six CLIP LayerNorm models (ViT-L/14 and ViT-B/16, with and without reconstruction negatives) read it as a cue for "fake" (+2.8 to +8.5). So a test set whose fakes are more compressed than its reals deflates the first group and inflates the second, and the reverse. (3) **The frozen-feature probe is the most exposed:** UnivFD linear responds with -30.6 points to JPEG and +13.0 to downsizing, in line with its high leak dependence in Section 5.4 (+3.5 points per +0.1 leak) and with the claim of Pagon et al. that frozen general-purpose features solve many benchmarks. SPSL, which uses frequency maps, and Meso4 (at chance) do not respond. JPEG quality 40 is a strong intervention and the clean group has four sets, so the table shows sensitivity, not the size of typical test-set errors.

## 6. Controlled tests of two training ideas

### 6.1 Nuisance erasure: a null result
ViT-B/16, 12 epochs, three seeds. Erasing identity (8 ArcFace PCA components), compression and resolution from the features raises the reconstruction-benchmark AUROC at 512 px from .577 (A1) to .620-.626, but a random concept of the same size (.616) and shuffled identity values (.626) do the same, erasure without reconstruction negatives does nothing (.575), and reconstruction negatives alone give .625. The eraser does remove linearly readable identity (held-out R² +.128 to -.084), so identity leakage is not what limits performance. Erasure costs 2 to 5 points on FaceShifter and DFDC. Details: `paper/draft.md`, Section 6.

### 6.2 Reconstruction negatives over 30 sets
ViT-L/14, 90 epochs, three seeds each, A2 minus A1 (mean AUROC points; per set in `outputs/tables/full_audit.md`, Section 6).

**Table 5. Effect of reconstruction negatives by set family.**

| family | sets | mean change | notable sets |
|---|---|---|---|
| editing | 3 | +10.3 | CollabDiff +20.0, StyleCLIP +8.9, e4e +2.1 |
| synthesis | 8 | +4.5 | WhichFaceIsReal +18.1, MidJourney +5.0, DiT +4.9, SiT +4.4 |
| face-swap | 11 | -0.7 | InSwapper -7.2, DeepFaceLab -1.8, SimSwap +1.3, UniFace +2.8 |
| reenactment | 6 | -1.3 (median -3.5) | Wav2Lip -7.7, SadTalker -7.4, FOMM -4.5, TPSM +12.8, LIA +1.3 |
| in the wild | 2 | -1.9 | WildDeepfake -2.0, DeepSpeak -1.7 |

Over all 30 sets the change is negative on 43% of sets, and on 65% of the face-swap and reenactment sets. The six source-clean sets change by -0.7 on average and the 24 leaky sets by +2.2: the gain is concentrated where a shortcut exists. The reconstruction benchmark, which is a fingerprint test by construction, gains +4.6 at 224 px and +9.3 at 512 px. TPSM (+12.8, all three seeds) is a large exception among reenactment sets; its leak is 0.94, and we have no explanation beyond the shortcut.

**Under matching** the largest gains shrink but survive: CollabDiff +20.0 to +6.8 (128 px), +12.4 (pair-min), +11.8 (pair-min + JPEG), all 3/3 seeds; StyleCLIP +8.9 to +3.7 / +5.0 / +9.2; WhichFaceIsReal +18.1 to +8.4 at 128 px.

### 6.3 Frequency-matched reconstruction negatives (A2f)
SD-VAE reconstructions have higher relative high-frequency energy than their own real frame in 83% of 400 pairs. A2f keeps each reconstruction's spectrum below 0.25 N and takes the rest from its real frame (unit test `tests/test_hf_swap.py`). ViT-B/16, 12 epochs, three seeds, change relative to A1: CollabDiff +14.4 (A2: +18.0), StyleCLIP +9.9 (+11.9), reconstruction benchmark 512 px unchanged (.627 vs .625), and the 224 px instability of A2 disappears (.609 vs .563); HeyGen becomes +10.3 (A2: +1.9) and StyleGAN-XL +11.6 (+6.0); the face-swap and reenactment losses stay (InSwapper -3.6, Wav2Lip -2.5, SadTalker -3.2, DFDCP -3.7, DFDC -3.1). **The high-frequency mismatch therefore explains at most about a fifth of the two largest gains and does not explain the losses; we do not claim a single mechanism.** This is consistent with, and does not add to, Dual Data Alignment's frequency-domain observation.

## 7. Supporting analyses (condensed; details in `paper/draft.md`)
- **Training budget:** 90 vs 12 epochs raises FF++ test AUROC (.950 to .973 for ViT-B/16) but not cross-dataset AUROC.
- **Backbone:** under the same recipe OpenAI CLIP ViT-B/16 (Celeb-DF .871) is far ahead of DINOv2 ViT-B/14 (.711) and LAION-2B CLIP ViT-B/16 (.664).
- **Temporal aggregation:** attention and conv heads trained on FF++ validation videos do not beat mean probability.
- **Robustness and calibration (ViT-L/14, three seeds):** Gaussian noise is the most damaging perturbation; A2 has lower ECE on Celeb-DF (.076 vs .137) but at the FF++-validation threshold far more false alarms (Celeb-DF FPR .23 vs .06; WildDeepfake .30 vs .04).
- **Efficiency:** ViT-B/16 492 images/s, ViT-L/14 121 images/s; neither idea adds inference cost.

## 8. Recommendations
1. Report a source-only score per test set, per feature group, next to every detector AUROC (`tools/source_control.py probe`).
2. Report AUROC on a matched copy as well (`tools/source_control.py match`); treat large single-set changes as a warning that the original number measures construction.
3. Summarise clean and leaky sets separately; do not rank the strongest detectors by their average over mixed sets.
4. Test any training component against a meaningless-replacement control, over several seeds, and report results per set family.

## 9. Limitations
Matching removes resolution and compression cues only, so Section 5.2 is a partial counterfactual. Training is FF++ only. External detectors are single official checkpoints run on our crops; the 12 DeepfakeBench detectors are older CNN models, and 6 of the 24 detectors are our own variants, so the rank-stability analysis of the strongest detectors rests on few independent detectors. DF40 results cover 24 of 40 methods and only the Celeb-DF domain; DeepSpeak is a 1,200-video subset. The reconstruction benchmark is built by us with the same VAE family as the training negatives. The eraser is linear. Leak probes are one family of low-level features; a stronger probe could find more leakage, never less. We have no in-the-wild 2024+ set: Deepfake-Eval-2024 and Celeb-DF++ require approvals we did not obtain.

## 10. Conclusion
On widely used face-deepfake test sets, much of the real-vs-fake signal sits in how the set was assembled. The leak is large (24 of 30 sets), compressing only one class of a clean set shifts most detectors by 5 to 31 AUROC points (in opposite directions for different detector families), matching resolution and compression changes single-set AUROCs by many points but leaves rankings nearly intact, and the coarse detector order is robust; the fine order among the strongest detectors is not, and detectors differ in how much they profit from the leak. Gains credited to training components need controls: nuisance erasure fails them, and reconstruction negatives help on synthesis and editing sets while doing nothing or harm on face-swap and reenactment sets.

## Appendix A. Where every number comes from
Table 1: `outputs/tables/table1_leak_30sets.md` (`outputs/E1_source_only/leak_probes.csv`). Tables 2 to 5, rank agreement, leak dependence, family means: `outputs/tables/full_audit.md` and `full_audit_auroc.csv` (`scripts/52_full_audit.py`); matched-set details `outputs/tables/counterfactual.md`. Controls: `outputs/E3_pilot/`, `outputs/E5_controls/`. Step log: `docs/MASTER_PIPELINE.md`.
