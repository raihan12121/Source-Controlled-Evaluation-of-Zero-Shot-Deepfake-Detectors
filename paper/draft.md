# Source-Controlled Evaluation of Zero-Shot Deepfake Detectors: What a Strong CLIP Baseline Does and Does Not Gain from Nuisance Erasure and Reconstruction Negatives

> DRAFT v0.1 (2026-10-13). Numbers come from `docs/MASTER_PIPELINE.md` and `outputs/`. Items marked **[PENDING]** wait for runs still in the queue (`outputs/queue.log`). Nothing here has been checked by a co-author.
> Working title. The earlier name "SANE-CLIP" is retired: the "nuisance-erased" part of the method failed its controls (Section 6).

## Abstract

Zero-shot cross-dataset deepfake detection is usually reported as a single AUROC per benchmark. We ask what those numbers measure. First, a *source-only control* (a classifier that sees only file metadata or low-level pixel statistics, never the face) separates real from fake on 11 of 12 DF40 subsets and on WildDeepfake, so part of the score on those sets can come from the data source, not the forgery. Second, we re-evaluate nine detectors on 17 sets split by this control and find that the ranking is only moderately stable (Spearman 0.55 at our main cut; set-bootstrap 95% CI 0.28 to 0.77; 0.60 to 0.83 across other cuts). Third, we test two plausible training ideas on top of a strong LayerNorm-tuned CLIP baseline (the GenD recipe): erasing nuisance concepts (identity, compression, resolution) from the features with a closed-form linear eraser, and adding Stable-Diffusion-VAE reconstructions of real faces as extra negatives. Random-concept and shuffled-identity erasure give the same gain as real identity erasure on our reconstruction benchmark, and the gain disappears when the reconstruction negatives are removed, so erasure itself is not the cause. Reconstruction negatives (three seeds, ViT-L/14) raise AUROC on the reconstruction benchmark (+4.6 at 224 px, +9.3 at 512 px) and on several latent-diffusion sets (CollabDiff +20.0, StyleCLIP +8.9, WhichFaceIsReal +18.1, DiT +4.9); they leave the source-clean sets unchanged on average and lower AUROC on several face-swap and reenactment sets (FaceShifter -3.0, WildDeepfake -2.0, HeyGen -2.5, SadTalker -7.4). We release the audit protocol, the controls and all checkpoints.

## 1. Introduction

Deepfake detectors are trained on one dataset (almost always FaceForensics++) and judged on others. Recent CLIP-based detectors report AUROCs above 0.95 on Celeb-DF. Two problems limit how much these numbers can be trusted. (i) Benchmarks differ in more than the forgery: resolution, codec, crop style and capture source can differ between real and fake videos, so a detector, or a trivial classifier, can score well without finding the manipulation. (ii) Method papers add components (alignment losses, adapters, augmentations, concept erasure) and attribute gains to them without controls that would show the gain survives when the component is replaced by something meaningless.

Contributions:
1. A **source-only control** for every evaluation set (Section 4) and its use to partition 17 sets into source-clean and source-leaky groups.
2. A **re-evaluation of nine detectors** on those sets, with the rank agreement between groups and a bootstrap over sets (Section 5).
3. **Controlled tests of two training ideas** on a strong baseline: nuisance erasure (null result against random and shuffled controls) and SD-VAE reconstruction negatives (a large gain on a reconstruction benchmark, with no net effect on the source-clean sets and moderate losses on several face-swap and reenactment sets) (Section 6).
4. Supporting analyses: training budget, backbone family, robustness, calibration and identity leakage (Section 7).

We do **not** claim a new state of the art. Our ViT-L/14 baseline reproduces the published recipe and lands near published numbers (Section 5.1).

## 2. Related work

(Only claims that were read in search results on 2026-10-18 are stated here; each citation is listed in `paper/references.md` with its verification status. The search was a set of web searches, not a systematic review.)

**CLIP-based and adapter-based detectors.** UnivFD [Ojha et al., CVPR 2023] showed that a frozen CLIP feature space with nearest-neighbour or linear probing generalises to unseen generators far better than a trained real-vs-fake network, which tends to treat unseen fakes as "real". GenD [Yermakov et al., WACV 2026, arXiv 2508.06248] fine-tunes only the LayerNorm parameters (about 0.03% of the encoder) of a pre-trained encoder, applies L2 normalisation and metric learning on the normalised features, and reports that training on real-fake pairs from the same source video is essential to avoid shortcut learning; its later versions cover CLIP, Perception Encoder and DINO encoders on 14 deepfake video datasets. Our A1 baseline follows this recipe. Effort [Yan et al., ICML 2025] splits the feature space by SVD into a frozen principal subspace and an adapted residual subspace (about 0.19M trainable parameters). Forensics Adapter [Cui et al., CVPR 2025] adds a lightweight adapter (5.7M trainable parameters) that learns blending-boundary artifacts and exchanges information with CLIP tokens. SBI [Shiohara and Yamasaki, CVPR 2022] trains on self-blended images built from single real images.

**Reconstruction-based fake generation.** Aligned Datasets [Rajan et al., ICLR 2025] build fakes by passing real images through a latent-diffusion autoencoder without any denoising, so a detector must find decoder artifacts instead of content or format cues. Our reconstruction negatives apply this idea to face crops inside a LayerNorm-tuned CLIP detector, and our "aligned" benchmark is the corresponding test; **the idea is theirs, not ours.** Dual Data Alignment [NeurIPS 2025] extends alignment to the frequency domain for image detectors.

**Shortcuts and dataset bias.** Prior work reports compression and image-size biases in generated-image detection datasets ("Fake or JPEG?", arXiv 2403.17608), benchmark misalignment between how real and generated images are encoded (Choi et al., ACM WDC 2025), a silence cue that nearly separates real from fake clips in widely used audio-visual datasets (arXiv 2412.00175), and a skew of "real" images towards a few older, low-resolution datasets (arXiv 2509.21864). The benchmark suites DeepfakeBench [Yan et al., NeurIPS 2023] and DF40 [Yan et al., NeurIPS 2024] standardise preprocessing and add 40 manipulation techniques, including face-swap, reenactment, whole-face synthesis and attribute editing. To our knowledge from this search, none of these reports a source-only classifier score for each face-deepfake evaluation set and uses it to partition sets and re-rank detectors; this should be re-checked before submission because the search was limited.

**Concept erasure.** LEACE [Belrose et al., NeurIPS 2023] gives a closed-form linear eraser that prevents any linear classifier from detecting a concept while changing the representation as little as possible. We use a ridge-shrunk, optionally class-conditional variant of this projection (Section 3). We did not find prior use of it for deepfake-detection nuisance variables, but the search was not exhaustive.

**Positioning.** Our contribution is evaluative: a per-set source-only control, a controlled test of two training ideas whose benefit is usually asserted without such controls, and a three-seed accounting of what the reconstruction idea does on face data.

## 3. Method and baseline

**Baseline (A1).** CLIP ViT-L/14 or ViT-B/16 (OpenAI weights). Only LayerNorm affine parameters and a linear head are trained (40k trainable parameters for B/16, 103k for L/14). Features are L2-normalised; the logit is a fixed scale (10) times a linear head. Loss: cross-entropy plus alignment (alpha 0.1) and uniformity (beta 0.5) terms, as in GenD; Adam, learning rate warmed up from 1e-5 to 3e-4 then cosine to 1e-5, effective batch 128. We deviate from GenD in one place: a fixed logit scale of 10, chosen on FF++ validation (400-step validation AUROC 0.74 at scale 1, 0.835 at 10, 0.826 at 30). Batches are half same-source real/fake pairs. Training data: FF++ c23 only, official 720/140/140 split.

**Reconstruction negatives (A2).** With probability 0.2 per slot a real training face is passed through the Stable-Diffusion-1.5 VAE (`sd-vae-ft-mse`) encode and decode with the latent mean (no denoising) and labelled fake.

**Nuisance erasure (A3 to A5).** A closed-form LEACE-style linear eraser (own implementation, ridge-shrunk, optionally class-conditional) removes the linear predictability of nuisance variables from the L2-normalised features before the head: eight leading ArcFace-PCA identity components, logged JPEG quality, logged resize factor. It is refit every epoch on 4,096 augmented training samples.

**Evaluation.** Video-level AUROC (mean frame probability per video) is primary; frame-level for WildDeepfake because its video grouping is approximate. 95% CIs are bootstrap over videos. Operating thresholds are fixed on FF++ validation, never on a target set. All detectors, including external ones, are evaluated on **our** face crops and manifests (so SBI reaches 0.85 on Celeb-DF here versus 0.93 published).

## 4. Data and the source-only control

Training: FF++ c23 (frames from official-split videos). Evaluation: Celeb-DF v2, DFDC (2,267 kept videos), DFDCP (654 videos), DFD, WildDeepfake, FF++ test, FaceShifter, 12 DF40 subsets (face-swap, reenactment and fully synthetic generators), and an "aligned" benchmark we build: 3,000 real FFHQ faces and their SDXL-VAE reconstructions at 224 px and at native 512 px.

**Control.** For each set we train a gradient-boosted classifier, with cross-validation grouped by source video, on (a) metadata only (original size, extension) and (b) low-level pixel statistics, and report its AUROC. A value near 0.5 means the set cannot be solved without the face; a high value flags a shortcut. Results: 11 of 12 DF40 subsets and WildDeepfake are flagged (pixel statistics 0.82 to 0.995, many with metadata alone at 1.0); Celeb-DF (0.45), DFDCP (0.44), DFD (0.53) and DF40-DeepFaceLab (0.57) are clean; DFDC (0.64) is borderline. The aligned benchmark is a *fingerprint* test by construction (the fake is a VAE reconstruction), so a high source-only score there is expected and not a confound in the same sense.

## 5. Re-evaluating detectors

### 5.1 Reproduction
Our ViT-L/14 (A1, 90 epochs, one seed) reaches video AUROC 0.946 on Celeb-DF and 0.888 on DFDC; published GenD reports 0.960 and 0.871. External detectors run from their official FF++ checkpoints: Effort, Forensics Adapter, SBI (FFc23 weights), Xception (DeepfakeBench); plus UnivFD-style frozen-CLIP linear and kNN probes trained on FF++. [Table T8: `outputs/tables/T8_baselines.md`.]

### 5.2 Ranking under source control
Nine detectors, 17 sets, split at source-only AUROC 0.7 into 5 source-clean and 12 source-leaky sets. Mean AUROC and rank per group (`outputs/tables/T_audit.md`):

| detector | clean mean (rank) | leaky mean (rank) |
|---|---|---|
| GenD recipe L/14 (ours, 3 seeds) | .924 (1) | .782 (3) |
| + recon negatives L/14 (ours, 3 seeds) | .917 (3) | .822 (1) |
| GenD recipe B/16 (ours) | .862 (5) | .726 (5) |
| Effort | .898 (4) | .816 (2) |
| Forensics Adapter | .918 (2) | .709 (6) |
| SBI | .826 (6) | .638 (9) |
| Xception | .763 (7) | .681 (7) |
| UnivFD linear | .752 (8) | .781 (4) |
| UnivFD kNN | .648 (9) | .643 (8) |

Spearman rank agreement between groups: 0.55 (CI 0.28 to 0.77) at the 0.7 cut; 0.60 (0.35 to 0.82) at 0.6; 0.83 (0.35 to 0.92) at 0.85; 0.70 (0.35 to 0.87) at 0.9. **The honest reading is moderate instability, not a reshuffling**: the top-tier ordering is broadly preserved, individual detectors move by up to four places (Forensics Adapter 2 to 6, UnivFD linear 8 to 4, Effort 4 to 2), and the intervals are wide because there are only nine detectors and five to ten sets per group.

**Confound inside this comparison (must be stated in the paper).** The leaky group is mostly fully synthetic or latent-diffusion generators and reenactment, while the clean group is mostly face-swap. Group differences therefore mix source leakage with generator family. A source-matched re-collection of the leaky sets would be needed to separate them; we do not have one.

## 6. Controlled tests of two training ideas (ViT-B/16, 12 epochs, 3 seeds, mean ± std)

| variant | FF++ test | FaceShifter | Celeb-DF | DFDCP | DFDC | Wild | aligned 224 | aligned 512 |
|---|---|---|---|---|---|---|---|---|
| A1 pairing only | .950±.002 | .766±.010 | .871±.008 | .838±.004 | .787±.003 | .931±.008 | .620±.006 | .577±.007 |
| A2 + recon negatives | .939±.002 | .739±.007 | .878±.004 | .812±.004 | .753±.005 | .933±.009 | .563±.052 | .625±.007 |
| A3 + recon + identity erasure | .931±.002 | .719±.004 | .869±.008 | .814±.020 | .761±.002 | .911±.012 | .593±.034 | .626±.013 |
| A5 + recon + full erasure | .933±.002 | .729±.006 | .866±.004 | .822±.008 | .755±.004 | .909±.011 | .645±.022 | .620±.011 |
| C1 + recon + random-concept erasure | .938±.006 | .742±.010 | .884±.004 | .803±.013 | .759±.004 | .939±.015 | .585±.077 | .616±.014 |
| C2 + recon + shuffled-identity erasure | .940±.003 | .739±.023 | .875±.003 | .828±.011 | .752±.012 | .925±.013 | .643±.062 | .626±.003 |
| C3 identity erasure, no recon | .943±.002 | .736±.016 | .863±.003 | .839±.013 | .784±.003 | .906±.007 | .598±.010 | .575±.002 |

**Erasure is not the cause.** The aligned-512 gain over A1 (+4.3 to +4.9 points) is reproduced by random-concept (C1) and shuffled-identity (C2) erasure, is the same without any erasure (A2, .625), and vanishes when recon negatives are removed (C3 .575 = A1 .577). The eraser does remove linearly readable identity (held-out ridge R² of 8 ArcFace components from the features: +.128 for A1, −.068 for A3, −.084 for A5, versus +.109 and +.113 for the C1/C2 controls), so identity leakage is not what limits performance on this benchmark. Erasure costs 2 to 5 points on FaceShifter and DFDC. Our seed-0 pilot had suggested a +7.3 gain; three seeds shrink it to about +4.5, a reminder that single-seed ablations over-state effects.

**Reconstruction negatives: large, repeatable gains on reconstruction and latent-diffusion sets; no effect on most real face-swap sets; clear losses on a few.** ViT-L/14, 90 epochs, three seeds each for A1 (paired) and A2 (+ reconstruction negatives); video AUROC, mean over seeds, A2 minus A1 in points (all three seeds have the same sign unless marked):

| set (source-only AUROC) | A1 | A2 | change | note |
|---|---|---|---|---|
| FF++ test (.53) | .984 | .983 | -0.1 | |
| Celeb-DF (.45) | .940 | .942 | +0.2 | signs differ across seeds |
| DFDCP (.44) | .873 | .862 | -1.0 | signs differ |
| DFDC (.64) | .882 | .880 | -0.3 | signs differ |
| DFD (.53) | .941 | .936 | -0.5 | consistent |
| WildDeepfake (.86) | .934 | .914 | -2.0 | consistent |
| FaceShifter (.60) | .843 | .813 | -3.0 | consistent (-0.4, -4.0, -4.6) |
| DF40 DeepFaceLab (.57) | .983 | .965 | -1.8 | consistent |
| DF40 SimSwap (.84) | .820 | .832 | +1.3 | signs differ |
| DF40 HeyGen (.92) | .812 | .787 | -2.5 | consistent |
| DF40 SadTalker (.82) | .546 | .471 | -7.4 | consistent |
| DF40 WhichFaceIsReal (.83) | .448 | .629 | +18.1 | consistent |
| DF40 DiT (.87) | .632 | .681 | +4.9 | consistent |
| DF40 StyleGAN-XL (.95) | .963 | .971 | +0.8 | consistent |
| DF40 SD 2.1 (.98) | .986 | .992 | +0.6 | consistent |
| DF40 MidJourney (.98) | .622 | .672 | +5.0 | signs differ (-3.1, +6.8, +11.3) |
| DF40 PixArt (.99) | .987 | .997 | +1.0 | consistent |
| DF40 CollabDiff (.99) | .759 | .959 | +20.0 | consistent |
| DF40 StyleCLIP (.99) | .872 | .961 | +8.9 | consistent |
| aligned 224 | .768 | .814 | +4.6 | consistent |
| aligned 512 | .630 | .723 | +9.3 | consistent |

Averaged over sets, the source-clean group (source-only AUROC below 0.7, n = 8 including FF++ test and FaceShifter) changes by +0.2 / +0.9 / -0.1 points in seeds 0 / 1 / 2, i.e. nothing, while the source-leaky group (n = 13) changes by +3.2 / +4.0 / +5.1. The leaky-group gain is concentrated in four sets (CollabDiff, WhichFaceIsReal, StyleCLIP, DiT) plus the aligned benchmark. The consistent losses are small to moderate on face-swap and reenactment sets (FaceShifter -3.0, DeepFaceLab -1.8, Wild -2.0, HeyGen -2.5, SadTalker -7.4). The seed spread of A1 itself is about 0.1 to 1.2 points on the clean sets (up to 4.7 on WhichFaceIsReal), so differences below about 1 point are not interpretable. The sets that gain most also have source-only AUROC of 0.83 or higher (CollabDiff, StyleCLIP, WhichFaceIsReal), so we **cannot separate a genuine VAE-decoder artifact from the source shortcut with the data we have.**

## 7. Supporting analyses

**Training budget.** 90 epochs versus 12 raises FF++ test AUROC (B/16: .950 to .973) but not cross-dataset AUROC (B/16 90 epochs: Celeb-DF .879, Wild .889 versus .871/.931 at 12 epochs; L/14: FaceShifter .834 versus .862, DFDCP .874 versus .901 at 12 epochs). More fine-tuning buys in-domain fit.

**Backbone.** Under the same recipe and 12 epochs (B-sized, one seed), OpenAI CLIP is far ahead of DINOv2 ViT-B/14 (A1: Celeb-DF .711, DFDC .716, Wild .803, FF++ test .920) and of LAION-2B CLIP ViT-B/16 (A1: Celeb-DF .664, DFDC .669, Wild .796, FF++ test .850). The ranking of training ideas should not be assumed to transfer across pretraining sets. Adding reconstruction negatives (A2) to LAION CLIP changes Celeb-DF .664 to .704 and Wild .796 to .851 but lowers DFDCP .767 to .703 and FaceShifter .663 to .627; to DINOv2 it changes Celeb-DF .711 to .700 and FF++ test .920 to .890. Single seed each, so these are indicative only. The gain from reconstruction negatives is therefore not stable across pretraining sets.

**Robustness** (ViT-B/16, 3-seed means, Celeb-DF video AUROC, 6,000-frame balanced subsample): clean .856 (A1) / .867 (A2); JPEG-50 .787 / .809; blur .790 / .779; noise .677 / .695. Gaussian noise is the most damaging perturbation for every model (up to −18 points). Reconstruction negatives do not give consistent robustness gains and are worse on DFDC. ViT-L/14 is the most robust model.

**Calibration.** All models are poorly calibrated out of domain (ECE 0.07 to 0.21). A threshold fixed at 5% FPR on FF++ validation gives target FPR from 4% to 23%.

**Robustness and calibration at ViT-L/14 (three seeds each, A1 / A2, video AUROC on the fixed 6,000-frame subsample).** Celeb-DF: clean .937 / .937, JPEG-50 .903 / .905, 0.5x resize .866 / .884, blur .845 / .854, noise .845 / .856. DFDC: clean .833 / .824, JPEG-50 .808 / .805, noise .782 / .784. WildDeepfake: clean .936 / .916, resize .936 / .938, blur .931 / .942, noise .870 / .877. Reconstruction negatives give no robustness gain beyond differences of about 1 point, except a small gain under blur and resizing on WildDeepfake and Celeb-DF; they do not repair the loss on clean WildDeepfake. Expected calibration error is lower for A2 on Celeb-DF (.137 to .076) and WildDeepfake (.135 to .095) and unchanged on DFDC (.172 / .168). However, at the operating point fixed on FF++ validation (5% FPR) A2 produces many more false alarms on other sets: video FPR .23 versus .06 on Celeb-DF and .30 versus .04 on WildDeepfake (TPR .92 versus .79 and .89 versus .75). Better AUROC-independent calibration therefore does not mean a transferable threshold: reconstruction negatives shift the score distribution of real faces from other sources upward.

**Efficiency.** B/16: 492 images/s, 40k trainable parameters, 0.67 GB peak; L/14: 121 images/s, 103k parameters, 1.7 GB. Reconstruction negatives and the eraser add no inference cost.

**Temporal aggregation (E10).** On frozen features of the 90-epoch checkpoints (up to 16 frames per video, at most 400 videos per class per set), we compare plain mean probability with mean logit, max, top-25% mean, and attention-pooling and 1D-conv heads trained only on FF++ validation videos (5 seeds averaged). No aggregator beats the mean consistently. Differences are mostly within 2 points and change sign across sets: for ViT-L/14 A1 the best alternative on Celeb-DF is mean-logit (.944 vs .943), on DFDC top-25% (.887 vs .883), while attention is worse on DFDCP (.858 vs .874) and DFDC (.873 vs .883). The one visible gain is ViT-B/16 on WildDeepfake (attention .920, max .919 vs mean .885), where there are only 174 videos and the interval is wide. We therefore keep mean probability as the video score. (These numbers use the capped video sample, so the mean-probability column differs by up to 0.01 from the full-set tables.)

## 8. Limitations

- Single seed for all 90-epoch runs until the queued extra seeds finish; three seeds only for the 12-epoch ViT-B/16 study.
- External detectors are run on our crops, which differ from their native preprocessing; absolute numbers are not comparable to their papers.
- The aligned benchmark is constructed by us; SD-1.5-VAE training negatives and SDXL-VAE test fakes are from one VAE family. It measures VAE-reconstruction detection.
- The clean/leaky split uses one threshold on a classifier we chose; we report other cuts. The groups also differ in generator family (Section 5.2).
- Erasure here is linear only; nonlinear leakage was measured in a held-out check but not removed.
- Video detectors and larger training sets are out of scope.

## 9. Conclusion

Gains attributed to a training component need a control that replaces the component with something meaningless; ours show the apparent benefit of nuisance erasure comes from the data it was paired with. Evaluation sets should be accompanied by a source-only score; on the sets we tested it changes the ordering of detectors moderately and flags most of DF40. Reconstruction negatives help on reconstruction and some latent-diffusion artifacts, with no net effect on the source-clean sets and losses on several face-swap and reenactment sets.

## Appendix A: reproducibility

Code: `scripts/` (numbered pipeline; `30_run_ladder.py` for ablations, `l14_seed.sh` for long runs, `40_`–`43_` for analyses). Master log: `docs/MASTER_PIPELINE.md`. Queue and logs: `outputs/queue.txt`, `outputs/queue.log`. Hardware: one 8 GB GPU, 15 GB RAM; ViT-L/14 needs gradient checkpointing (36 images/s with, 2.9 without).
