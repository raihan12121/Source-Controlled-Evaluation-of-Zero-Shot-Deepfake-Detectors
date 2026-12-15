# Phase 6 results: related work and novelty

Date: 2026-12-04. This document follows the Phase 6 plan in `paper/AUDIT_draft_v4.md`, Section D ("Related work and novelty").
- **Scope:**
  - It closes the draft's TO-DO: Pagon et al. and DF40's resolution analysis were read in full.
  - It verifies every reference proposed for the related-work section.
  - It builds the comparison table.
  - It restates the novelty claim using the Phase 5 framing (low-level separability).
- **The manuscript has not been edited.** Phase 8 does the rewrite. Verified entries were added to `paper/references.md`. Nothing is committed.
- **How references were verified:** every reference below was checked against the publisher, proceedings or arXiv page on 2026-12-04, for title, authors, venue and year. The column "read" says how much of each paper was read for this document. A reference read only from its abstract may be cited only for what the abstract says.

## 1. Verified references

### 1.1 New references (proposed by the audit or found in the search)

| key | reference | verified at | read |
|---|---|---|---|
| Torralba2011 | A. Torralba, A. A. Efros. Unbiased Look at Dataset Bias. CVPR 2011, pp. 1521–1528, doi:10.1109/CVPR.2011.5995347. | CVF / MIT project page, mlanthology | abstract and summary |
| Geirhos2020 | R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge, F. A. Wichmann. Shortcut Learning in Deep Neural Networks. Nature Machine Intelligence 2(11):665–673, 2020, doi:10.1038/s42256-020-00257-z; arXiv:2004.07780. | Springer Nature, arXiv | abstract (Perspective article) |
| Frank2020 | J. Frank, T. Eisenhofer, L. Schönherr, A. Fischer, D. Kolossa, T. Holz. Leveraging Frequency Analysis for Deep Fake Image Recognition. ICML 2020, PMLR 119:3247–3258; arXiv:2003.08685. | PMLR | abstract |
| Durall2020 | R. Durall, M. Keuper, J. Keuper. Watch Your Up-Convolution: CNN Based Generative Deep Neural Networks Are Failing to Reproduce Spectral Distributions. CVPR 2020, pp. 7890–7899; arXiv:2003.01826. | CVF open access | abstract |
| Wang2020 | S.-Y. Wang, O. Wang, R. Zhang, A. Owens, A. A. Efros. CNN-Generated Images Are Surprisingly Easy to Spot… for Now. CVPR 2020, pp. 8695–8704; arXiv:1912.11035. | CVF open access | abstract |
| Dong2023 | S. Dong, J. Wang, R. Ji, J. Liang, H. Fan, Z. Ge. Implicit Identity Leakage: The Stumbling Block to Improving Deepfake Detection Generalization. CVPR 2023, doi:10.1109/CVPR52729.2023.00389; arXiv:2210.14457. | CVF open access, CVPR 2023 poster page | abstract |
| Cakiroglu2026 | M. O. Cakiroglu, Z. Lu, M. Dalkilic, H. Kurban. Where the Real Clips Came From: Corpus Identity in AI-Generated Video Detection. arXiv:2606.31004 (v1 30 Jun 2026; v2 3 Nov 2026, current). | arXiv abstract page | **v2 read in full** (HTML, verbatim, incl. Appendices A–N), 2026-12-04. That title is not in the v2 text; the toolkit is called VidAudit. Cite v2. |
| Layton2024 | S. Layton, T. Tucker, D. Olszewski, K. Warren, K. Butler, P. Traynor. SoK: The Good, The Bad, and The Unbalanced: Measuring Structural Limitations of Deepfake Media Datasets. USENIX Security 2024, pp. 1027–1044. | USENIX program page, artifact appendix | abstract, artifact appendix and slides only: class imbalance, base-rate-aware evaluation, reproducibility. **Read before citing more than that.** |
| Cheng2026 | J. Cheng, R. Yan, Z. Yan, Y. Gan, X. Zhang, Z. Wang, W. Peng, L. Liang. A Sanity Check for Multi-In-Domain Face Forgery Detection in the Real World. CVPR 2026, pp. 21306–21315; arXiv:2512.04837. | CVF open access | abstract only: in multi-domain training, domain differences outweigh the real/fake signal; proposes DevDet. Full author list copied from arXiv/CVF, 2026-12-04. |
| Astrid2026 | M. Astrid, N. M. Foteinopoulou. File Size as a Potential Dataset Bias in Audio-Visual Deepfake Data. arXiv:2611.32979 (24 Nov 2026); accepted at the WACV 2027 Workshop on Synthetic Realities and Data in Biometric Analysis and Security (per arXiv comments). | arXiv | full HTML v1 |

### 1.2 Existing references: updates

| key | change |
|---|---|
| Pagon2026 | **Read in full** (HTML v1). Authors: Samuel Pagon, Yixuan Shen, Feng Liu (Drexel University), Vishal Asnani (Adobe Research). arXiv preprint, no venue. The TO-DO is closed (§2.1). |
| Yan2024DF40 | Venue confirmed: NeurIPS 2024 Datasets and Benchmarks Track (NeurIPS proceedings page). Main text and appendix to A.4.1 read verbatim; A.4.2–A.6 only as a summary. The draft's description is corrected in §2.2. |
| Keuper2025 | Published as "Position: We need to re-think the concept of 'real' images", ICML 2026, PMLR 306:170978–170988 (title differs from arXiv:2509.21864). Cite the PMLR version. |
| Chandra2025 | Authors: N. A. Chandra, R. Murtfeldt, L. Qiu, A. Karmakar, H. Lee, E. Tanumihardja, K. Farhat, B. Caffee, S. Paik, C. Lee, J. Choi, A. Kim, O. Etzioni (arXiv v4, 27 May 2025; the author order differs in an earlier version, so cite v4). |
| Choi2025 | Still read from the abstract only (as noted in October). Cite only what the abstract says, or read it. |

### 1.3 Found by search but not verified: do not cite

A search surfaced secondary-source claims about GenImage's compression and resolution confounds, and a 2026 video-detector motion-bias audit. Neither primary paper was located or read. They are **not** in the reference list. If the authors want to cite them, the primary papers must be found and read first.

Cakiroglu et al. also cite related work this audit has not verified or read: Liu & He 2025 ("A decade's battle on dataset bias"), Guillaro et al. 2025 (bias-free training for AI-generated image detection), Fang et al. 2026 (a quality shortcut in AI-generated video detection), Michels et al. 2026 (arXiv:2607.00948, motion-based video detection biases, probably the second unverified paper above), Du et al. 2026 (G2VD), and Kundu et al. 2025. None is about face-deepfake test sets, going by its title. They are candidates for the related-work section only after verification.

## 2. Closing the TO-DO

### 2.1 Pagon et al. (arXiv:2606.26384), read in full

**What they do:**
- **Probes:** linear probes (logistic and ridge regression) on layer-wise mean-pooled features of frozen self-supervised models: V-JEPA 2 (video), DINOv3 (image), XLS-R (audio).
- **Setup:** trained on a source dataset and tested on a target benchmark: AIGVDBench (video), **Celeb-DF++** (image setting, trained on Celeb-DF v2, 224 px aligned face crops, 32 frames per video), and MLAAD v9 English (audio).
- **Finding:** the probes come close to bespoke detectors. On Celeb-DF++ the best probe reaches 79.7 macro AUC, against Effort's 83.0 frame-level as reported by the Celeb-DF++ paper.
- **Fréchet margin:** a margin between real and fake groups in the same feature space correlates with per-generator difficulty, with no CIs reported.
- **Recommendation:** a frozen-SSL probe as a sanity check during benchmark construction.

**What they do not do:**
- No probe that excludes the face or uses low-level statistics only.
- No real-vs-real control, matched counterfactual, propensity matching, or one-class degradation experiment.
- No analysis of resolution, compression or format differences between real and fake.
- One benchmark per modality.
- On Celeb-DF++ the paper does not name the generators or say how frame scores are aggregated.

**Overlap with this paper:** both use Celeb-DF++ and both ask what a benchmark measures. Their probe sees the face content, so it measures how easy the task is for a general representation. Ours uses no learned representation: hand-crafted low-level statistics (colour, sharpness, spectrum, compression, computed over the whole 224 crop) and a border subset computed on the outer 20% band of the crop, which overlaps the edge of the face box by about 8.5% of the side (`scripts/47_leak_probes.py`; corrected in PHASE7 §2). It therefore measures low-level separability, not semantic content. It does see the face region, so it is **not** blind to the manipulation; E1 then splits that separability into construction and generator. **The draft's description of Pagon et al. is accurate, but its description of our own probe is not:** "ours deliberately never sees the forgery" must become "ours uses only hand-crafted low-level statistics". It should also add that they use Celeb-DF++, and drop the TO-DO.

### 2.2 DF40's resolution analysis (Yan et al., NeurIPS 2024 D&B, §4.3 and A.5.5)

**What DF40 shows:**
- §4.3 ("A Model Bias Toward the Resolution Gap Between Real and Fake") explains a training-side bias. Detectors trained on FF++ reals and face-reenactment fakes score far below chance on StyleCLIP: Table 5 gives Xception 0.006 and SPSL 0.002. The explanation: the training reals carry more high-frequency content than the training fakes, while the StyleCLIP test fakes carry more than the test reals.
- The evidence is a frequency visualisation. There is no resize or resolution-matched control, and the native resolutions of real and fake are not stated.
- The test-only subsets pair fakes with other real sources: MidJourney and WhichFaceIsReal with FFHQ, HeyGen with VFHQ, CollabDiff and StyleCLIP with CelebA, DeepFaceLab with UADFV. The trainable synthesis and editing generators were fine-tuned on FF++ and Celeb-DF reals.
- Evaluation is frame-level AUC with no error bars.

**Correction to the draft.** "DF40 itself warns that a real-fake resolution gap can distort AUROC" should become: "DF40 attributes below-chance AUC on StyleCLIP to a detector bias learned from a real-fake resolution gap in the training data (§4.3), without a resolution-controlled test." The difference matters: DF40 explains a training-side failure, while this paper measures and controls the test-side construction. That includes the test-only subsets above, which our Phase 2 provenance table and E1 cover.

## 3. Comparison table

All entries come from the verified sources above. "Read" levels are in §1; claims about a paper's *content* are limited to what was read.

| work | data | method | finding | limitation (as read) | what this paper adds |
|---|---|---|---|---|---|
| Torralba & Efros 2011 | object-recognition datasets | cross-dataset tests, "name that dataset" | datasets carry their own bias | not about forensics | the same question for face-deepfake test sets, per set and per feature group |
| Geirhos et al. 2020 | (perspective) | — | models adopt shortcuts that do not generalise | conceptual | measured shortcut candidates and a detector-side test (E4) |
| Frank et al. 2020; Durall et al. 2020 | GAN images | frequency analysis | GAN upsampling leaves spectral artifacts | about the generator's trace, not set construction | separates generator traces from construction (E1) |
| Wang et al. 2020; Ojha et al. 2023 | CNN-/diffusion-generated images | train on one generator, test on many | detectors can generalise across generators | not about test-set construction | asks how much of cross-set AUROC needs no access to the manipulation |
| Dong et al. 2023 | FF++ and cross-dataset face sets | identity-aware training | detectors pick up identity cues | — (abstract) | identity-disjoint FF++ test: −0.2 to −0.3 points (Phase 3) |
| Yan et al. 2024 (DF40) | 40 methods | benchmark, >2,000 evaluations | resolution-gap bias in training explains below-chance AUC | no resolution-controlled test; frame-level; no error bars | per-set separability with CIs, construction controls (E1), matched re-scoring |
| Grommelt et al. 2024 | generated-image datasets | JPEG / size analysis | JPEG and size bias in generated-image datasets | not face deepfakes | face-deepfake sets; separability vs construction; detector-side tests |
| Smeu et al. 2025 | audio-visual deepfake sets | unsupervised learning | a leading-silence shortcut | audio-visual | — |
| Keuper & Keuper 2026 | (position) | — | "real" image collections are outdated and preprocessed | conceptual | — |
| Pagon et al. 2026 | AIGVDBench, Celeb-DF++, MLAAD | frozen-SSL linear probes | probes approach bespoke detectors; Fréchet margin | probe sees content; no construction controls; no CIs | hand-crafted low-level-statistics probe (no learned features) plus an outer-band subset; real-vs-real control; matched re-scoring; 30 + 21 face sets |
| Cakiroglu et al. 2026 | 4 AI-generated video benchmarks (GenVidBench, AIGVDBench, GenVideo, DVF), 6 real collections | container (frame-type counts), codec-motion and CLIP-appearance probes; real-vs-real "identity floor" with gates; one re-encoding recipe applied to both classes; real-only re-processing ladder; histogram-matched and paired tests; 8 detector feature sets | labels tied to the real clips' source corpus (frame-type counts alone: AUC 0.84–0.999); a fixed frame-type pattern brings it to 0.50 | face-manipulation detectors explicitly out of scope (App. I); no low-level image or border probe, no one-class degradation with symmetric control, no propensity matching | a per-set real-vs-real control reproducing each face set's own processing; image-statistics and border-only probes; one-class dose-response with symmetric arm; propensity-matched re-scoring of 24 face detectors |
| Layton et al. 2024 | deepfake media datasets | anomaly-detection framing, dataset-structure metrics | class imbalance and dataset composition bias results; base-rate-aware evaluation is poor | — (abstract) | construction differences between classes, not class balance |
| Cheng et al. 2026 | face-forgery data, multi-domain | training method (DevDet) | domain differences outweigh real/fake in multi-domain training | — (abstract) | test-set construction and its control |
| Astrid & Foteinopoulou 2026 | AV-Deepfake1M, FakeAVCeleb, DFDC | file size and duration | file size alone 70% AUC on AV-Deepfake1M; chance on DFDC | file-level only; no content detectors | file size is one of 46 features; dropping it changes our probe by 0.007 on average (Phase 2) |
| GenD (Yermakov et al. 2026) | cross-benchmark face sets | LayerNorm tuning, metric learning | same-source real-fake pairs avoid shortcuts | — | our baseline follows it |
| Rajan et al. 2025; Chen et al. 2025 (DDA) | latent-diffusion images | aligned / reconstruction training; frequency alignment | reconstructions help; frequency mismatch remains | not face deepfakes | reconstruction negatives on faces; gain is decoder-specific (E6) |

## 4. Novelty claim (separability framing)

The audit's proposed claim was "a face-free (outer-band) source-only probe *combined with* a matched counterfactual, a one-class intervention, and propensity-matched re-scoring over 24 detectors". Two verified works now cover parts of it outside face deepfakes:
- **Cakiroglu et al. 2026:** real-vs-real control and re-encoding intervention, for AI-generated video.
- **Astrid & Foteinopoulou 2026:** a file-level bias.

The claim must therefore be narrower and must cite them.

**Defensible statement** (checked against Cakiroglu et al. v2 read in full, 2026-12-04; Layton et al. and Cheng et al. abstracts):

> To our knowledge, this is the first audit of face-deepfake test sets that combines (i) a per-set probe of low-level separability built only from hand-crafted image statistics (no learned features), with an outer-band subset and uncertainty, over 30 test sets and the 21 Celeb-DF++ generators; (ii) a same-pipeline real-vs-real control that reproduces each set's own processing and splits its separability into construction and generator effects (real-vs-real controls for AI-generated video: Cakiroglu et al. 2026); (iii) one-class degradation with a dose-response and a symmetric control; and (iv) propensity-matched re-scoring of 24 detectors. Our main empirical findings are a negative result and a split:
> - controlling the measured cues barely changes detector scores or rankings;
> - a border-shortcut pattern appears in the FF++-trained CNN detectors only.

**Words to avoid:**
- "first" without "to our knowledge";
- "face-free", "border-only" or "never sees the face / forgery": the border features use the outer 20% band, which overlaps the face box, and the other features use the whole crop (use "outer-band features" and "low-level image statistics");
- "leakage" outside the sets of PHASE5 §1.1;
- any claim that the real-vs-real control or the re-encoding intervention is new as a *method*.

## 5. Draft related-work paragraph for Phase 8 (not inserted into the manuscript)

> **Benchmarks and shortcuts.** Dataset bias in vision [Torralba & Efros 2011] and shortcut learning [Geirhos et al. 2020] are long-standing concerns. For generated images, spectral artifacts of upsampling make generator traces easy to detect [Frank et al. 2020; Durall et al. 2020], and JPEG and image-size differences between real and generated images bias common datasets [Grommelt et al. 2024]. Audio-visual deepfake sets contain a leading-silence shortcut [Smeu et al. 2025] and a file-size bias [Astrid & Foteinopoulou 2026], and the "real" images of current benchmarks come from a few old, preprocessed collections [Keuper & Keuper 2026]. DF40 [Yan et al. 2024] attributes below-chance detection of StyleCLIP fakes to a bias learned from a real-fake resolution gap in training data. For AI-generated video, Cakiroglu et al. [2026] show that labels are tied to the source corpus of the real clips, using real-vs-real controls and a fixed re-encoding; they leave face-manipulation detectors out of scope. Dataset composition and class imbalance also bias deepfake results [Layton et al. 2024], and in multi-domain face-forgery training domain differences can outweigh the real/fake signal [Cheng et al. 2026]. Pagon et al. [2026] show that linear probes on frozen self-supervised features approach bespoke detectors on AIGVDBench, Celeb-DF++ and MLAAD. Their probe uses learned representations of the content. Ours uses only hand-crafted low-level image statistics, is paired with a same-pipeline real-vs-real control, and is followed by detector-side tests on face-deepfake test sets.

The paragraph uses only claims read in the sources. Phrasing may change in Phase 8; the facts may not.

## 6. Still open after Phase 6

1. **Done 2026-12-04:** Cakiroglu et al. v2 read in full; the §4 wording holds. They exclude face-manipulation detectors and use no low-level image or border probe, no one-class degradation with symmetric control and no propensity matching. Their real-vs-real control and re-encoding are precedents and must be cited as such.
1a. **Read Layton et al. 2024 and Cheng et al. 2026** beyond the abstract if cited for more than one line; verify the related works Cakiroglu et al. cite (§1.3) before using any.
2. **Read Choi et al. 2025** beyond the abstract, or limit its citation to the abstract.
3. **Optional:** read Dong et al. 2023 and Frank et al. 2020 beyond the abstract if the paper uses more than the one-line characterisation above.
4. **The GenD DFDC split check** (Phase 5 R1) is still open; it is about GenD's evaluation, not its related-work entry.
