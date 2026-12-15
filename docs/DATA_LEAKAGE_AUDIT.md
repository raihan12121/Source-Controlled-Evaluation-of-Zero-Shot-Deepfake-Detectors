# Data leakage audit: why it happened and how to fix it

Project: SANE-CLIP deepfake-detection study. Audit date: 2026-11-17. Every number comes from a file in the project (listed in Section 8). "Leak" below means the AUROC of a simple classifier that never looks at the forgery.

## 1. Short answer

There are **two different kinds of leakage** in this project, and they have very different sizes.

| kind | what it is | found? | size |
|---|---|---|---|
| **A. Classic train/test leakage** | test information reaches training, model selection or thresholds | **Essentially no.** One small, real exception inside FF++ (identity overlap between splits) | in-domain AUROC off by 0.14 to 0.25 points |
| **B. Source (shortcut) leakage** | real and fake images in a test set differ in ways unrelated to the manipulation, so the set can be solved without the face | **Yes, large** | 24 of 30 test sets at 0.70 or higher, 16 at 0.85 or higher |

**Why B happened, in one sentence:** the test sets were built from *different processes* for real and fake images, and the more different the processes, the bigger the leak. Where the fakes were made from the same videos and passed through the same pipeline (Celeb-DF, DFDCP, DFDC, DFD) the leak is 0.54; where a different generator re-rendered the faces it is 0.84; where the fakes were generated from scratch it is 0.95.

## 2. Checks for classic train/test leakage (A)

| # | check | result | evidence |
|---|---|---|---|
| A1 | Do FF++ train, validation and test share videos? | **No** | `manifests_report.json`: leakage list empty |
| A2 | Do test sets contain images that nearly duplicate training images? | **No, but weak test** | perceptual-hash check on 400 crops per set against 3,000 training crops: 1 near-duplicate in 57 sets (DFDC, 1 of 400); sampled, so low power |
| A3 | Do test sets contain people seen in training? (ArcFace, one real face per video, 150 videos per set) | **No** for all external sets | share of faces with cosine >= 0.45 to any training face: Celeb-DF 0%, DFDCP 0%, DFDC 0%, DFD 0%, WildDeepfake 0%, DeepSpeak 0%, DF40 shared reals 0%, 4 other DF40 real sources 0 to 4% (2 of 49 faces for DeepFaceLab) |
| A4 | **Do FF++ validation and test contain people seen in FF++ training?** | **Yes, partly** | **14.9% of validation and 13.7% of test real videos** have a strong identity match in training (reference: 80% for training videos against other training videos) |
| A5 | How much does A4 inflate the in-domain score? | **Little** | FF++ test AUROC without the 18 overlapping identities: ViT-L/14 A1 .9857 to .9843 (-0.14), A2 .9853 to .9834 (-0.19), ViT-B/16 .9733 to .9708 (-0.25) |
| A6 | Is anything fitted on test data? | **No** | identity PCA is fit on training crops only (`05_identity.py`); checkpoint = best FF++ validation epoch; decision threshold = FF++ validation, 5% FPR; logit scale chosen on FF++ validation |
| A7 | Are reconstruction negatives made from test images? | **No** | built from training reals only; the reconstruction test set is FFHQ, which is not in training |
| A8 | Were choices made after looking at test results? | **Partly (forking paths)** | the ablation variants kept in the paper and the leak cut-off 0.7 were chosen after seeing results; mitigated by sensitivity analysis at 0.6 to 0.9 and by three seeds, but it should be stated |
| A9 | **Are the 30 test sets independent?** | **No** | **18 of the 24 DF40 sets reuse the same 2,000 real crops** (814 Celeb-DF videos); they differ only in their fakes. There are at most 13 independent real sources, not 30 (the shared Celeb-DF pool, 6 other external sets, and 6 DF40 sets with their own reals) |
| A10 | Did the external detectors see test data when their checkpoints were picked? | **Unknown** | we used official checkpoints; the original authors' selection procedure was not verified (some benchmark toolkits select by test score) |

**Reading.** A4 is a real but minor leak, inherited from the official FF++ split: the same YouTube person can appear in several videos across splits. It slightly flatters FF++ validation and test, and it cannot affect the cross-dataset results because the external sets contain no training identities (A3). A9 is the more important finding for the statistics: set-level bootstrap intervals in the paper treat the 24 DF40 sets as independent although 18 share their real images, so they are somewhat too narrow.

## 3. Root causes of source leakage (B)

### Cause 1. Real and fake images were stored differently (dataset packaging)
In 7 sets the size and file type alone separate real from fake with AUROC **1.00**, before any pixel is looked at.

| set | native real vs fake size | metadata-only AUROC | all-feature leak |
|---|---|---|---|
| DF40 CollabDiff | 178x218 vs 512x512 | 1.00 | 1.00 |
| DF40 StyleCLIP | 178x218 vs 1024x1024 | 1.00 | 1.00 |
| DF40 PixArt | 256 vs 1024 | 1.00 | 0.98 |
| DF40 SD 2.1 | 256 vs 512 | 1.00 | 0.99 |
| DF40 MidJourney | 256 vs 1024 | 1.00 | 0.99 |
| DF40 HeyGen | 512 vs 256 | 1.00 | 0.90 |
| DF40 e4e | 256 vs 1024 | n/a | 1.00 |
| DeepSpeak subset | 640x480 and 1280x720 vs 512x512 and 640x480 | n/a | 0.88 |

### Cause 2. The farther apart the fake and real processes, the bigger the leak
| how the fakes were made | sets | mean leak | range |
|---|---|---|---|
| from the **same videos**, same codec (Celeb-DF, DFDCP, DFDC, DFD) | 4 | **0.54** | 0.48 to 0.64 |
| re-rendered by another generator, reals shared from Celeb-DF (face-swap, reenactment) | 11 | **0.84** | 0.69 to 0.96 |
| face-swap or reenactment with their own reals | 2 | 0.80 | 0.69 to 0.90 |
| collected online or from a different source (WildDeepfake, DeepSpeak) | 2 | 0.88 | 0.88 |
| **generated from scratch or edited from other images** (diffusion, GAN, editing) | 11 | **0.95** | 0.85 to 1.00 |

Every generator leaves its own look (colour statistics, sharpness, spectrum, background rendering). Fakes derived from the same footage inherit the camera and codec of their source and so look like the reals. Even DeepSpeak, where each fake is generated from the same person and recording as a real video, stays at 0.72 to 0.90 after matching, because the generator re-renders the whole frame.

### Cause 3. Reals borrowed from another dataset
DF40 distributes mostly fake images. For 18 of 24 methods the reals are the same Celeb-DF frames, processed by a different pipeline than the fakes. All of the leak in those sets therefore comes from the fake side, and the 18 sets are copies of one real population (Section 2, A9).

### Cause 4. Standard preprocessing turns a size difference into a sharpness cue
Every detector expects 224 px, so small crops are enlarged (soft) and large ones shrunk (sharp). When real and fake have different native sizes, this common step converts the size mismatch into a frequency cue. Matching resolution and compression before resizing lowers the leak only from 0.887 to 0.851 on average over the 24 DF40 methods, and **11 of 24 methods stay at 0.85 or higher**: the matching removes the part caused by our own resampling and file packaging, not the part caused by the generator or the real source.

### Cause 5. Compression and codec differences
The intervention test (compress only one class of a clean set, JPEG quality 40) shifts AUROC by 5 points or more for **17 of 24 detectors**, by up to 31 points; resolution matters much less (2.8 points). So compression differences between real and fake are an active shortcut for most detectors. This is the one cause shown by an intervention and not only by correlation.

### Cause 6. Benchmark practice allows it
Test sets are released as fake images plus borrowed reals, without a source-control score, and results are averaged over sets of very different quality. Nothing in the usual protocol would reveal a shortcut.

## 4. Why detectors pick the shortcut up
A detector trained on FF++ learns whatever separates real from fake there. On a new set, any cue that correlates with the label (compression, frequency, colour) acts as extra signal, helpful or harmful depending on its direction. Detectors differ in direction: 16 of 24 read compression as a sign of "real", while our six CLIP LayerNorm models read it as a sign of "fake". The frozen-feature probe (UnivFD linear) is the most exposed (-30.6 points to JPEG, +13.0 to downsizing).

## 5. Solutions

### 5.1 For people who build test sets
1. **Process real and fake through one identical pipeline** (same crop from the original frame, same resolution, same codec and quality). Never mix pre-cropped fakes with reals from elsewhere.
2. **Release the reals with the fakes**, produced by the same pipeline.
3. **Derive fakes from the reals** wherever possible (same source footage), as Celeb-DF, DFDCP and DFD do; this is what gives leak 0.54 in our table.
4. For generated-from-scratch sets, add **matched reals** (reconstructions or real images passed through the generator's autoencoder and the same codec).
5. **Publish a source-only score per set** (`tools/source_control.py probe`) and a matched copy.

### 5.2 For evaluation (what to report and how)
1. Report **per-set AUROC with its leak score**; do not average clean and leaky sets.
2. Rank detectors **separately on clean sets**; do not rank the strongest detectors on a mix.
3. Add a **shortcut-sensitivity score** (AUROC change when only one class is compressed; `scripts/55_inject_leak.py`, `57_injection_analysis.py`). It should be near 0.
4. Use **cluster-aware statistics**: bootstrap over real sources, not over sets that share their reals.

### 5.3 For training
1. **Source-randomising augmentation:** apply random resolution and JPEG compression to *both* classes independently of the label, so compression and resolution carry no label information. (A hypothesis, not yet tested; the injection test is the natural check.)
2. Use the injection test as a **regression test** after every training change.
3. Prefer **paired same-source real/fake training data** (the GenD recipe already does).

### 5.4 Fixes for this project
| fix | why | effort |
|---|---|---|
| State A4 in the paper and, if wanted, add an **identity-disjoint FF++ re-split** (the 18 overlapping test identities and their 20 validation counterparts) | removes the only classic leak | 1 day, re-evaluation about 6 GPU hours |
| Replace set-level bootstrap by a **cluster bootstrap over real sources** (at most 13 clusters) in `scripts/52_full_audit.py`, `56_head_to_head.py` | A9 makes current intervals too narrow | half a day, no GPU |
| Run the **identity and near-duplicate checks on all test faces**, not samples | A2 and A3 are sample-based | 1 day, GPU |
| **Verify checkpoint selection** of Effort, Forensics Adapter and the DeepfakeBench models in their papers and code | A10 is unverified | 1 day, reading |
| Report the **post-hoc choices** (leak cut-off 0.7, kept ablation variants) in the paper, with the sensitivity table | A8 | 1 hour |
| Test **source-randomising training** (5.3) on ViT-B/16, then ViT-L/14 | the one positive-method candidate | 2 to 3 weeks |

## 6. What is not a leak
FF++ videos are split by video and no video crosses splits; the identity PCA, the model checkpoint and the decision threshold use training and validation data only; reconstruction negatives come only from training reals; none of the 30 external sets contains a person from FF++ training (A3).

## 7. Limits of this audit
Identity and near-duplicate checks use samples of 50 to 150 faces per set (one per video), except FF++ validation and test (131 and 134 of about 140 real videos). ArcFace cosine cut-offs are conventions, not proofs of identity. The cause analysis for Section 3 is correlational except for compression (Section 3, cause 5), where the intervention is causal. Grouping the sets by construction (Cause 2) is our reading of how each dataset was made, taken from the sets' contents and documentation, not from the original authors' scripts. The external detectors' own training and selection procedures were not audited (A10).

## 8. Where the numbers come from
`data/manifests/manifests_report.json` (A1, A2); `outputs/tables/identity_overlap.csv` and `scripts/59_identity_overlap.py` (A3); `outputs/tables/ffpp_identity_overlap_videos.csv` and `scripts/60_ffpp_identity_effect.py` (A4, A5); `scripts/05_identity.py`, `src/saneclip/engine.py` (A6); `outputs/E1_source_only/leak_probes.csv`, `source_only.csv` (Causes 1 and 2); `data/manifests/eval_df40_*.csv` (Cause 3, A9); `outputs/tables/counterfactual.md` (Cause 4); `outputs/tables/injection.md` (Cause 5); `docs/MASTER_PIPELINE.md` (history of every step).
