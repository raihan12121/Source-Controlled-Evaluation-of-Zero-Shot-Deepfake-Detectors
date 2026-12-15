# Project summary for the supervisor (simple version)

*Prepared 09 November 2026. Full paper draft: `paper/draft_v3.pdf`. All numbers come from the result files in the project.*

## 1. The question
Deepfake detectors are trained on one dataset (FaceForensics++) and then scored on other datasets. People compare detectors by these scores. **Do these scores measure how well a detector finds the fake, or partly how the test set was built?** For example, if the fake images are larger or more compressed than the real ones, a detector (or even a trivial program) can score well without finding any manipulation.

## 2. What we did
- Collected **30 test sets** (Celeb-DF, DFDC, DFDCP, DFD, WildDeepfake, a DeepSpeak subset, 24 DF40 methods) and **24 detectors** (our own CLIP-based models, Effort, Forensics Adapter, SBI, UnivFD, Xception and 12 DeepfakeBench models).
- Built a **"face-free" check** for each test set: a simple classifier that sees only colour, sharpness, frequency, compression and the image border, never the face. If it can still tell real from fake, the set contains a shortcut.
- Built **matched versions** of the test sets (same resolution and compression for real and fake) and tested **interventions** (degrading only one class).
- Tested two popular training ideas against proper controls, with three random seeds.

## 3. Main findings
1. **Shortcuts are common.** 24 of 30 test sets can be separated at 0.70 or higher without looking at the face, and 16 at 0.85 or higher. Only 6 are clean (Celeb-DF, DFDCP, DFDC, DFD, DF40-DeepFaceLab, DF40-FSGAN). See Figure 1 and Table 1.
2. **Compression is a real shortcut for detectors (causal test).** On clean sets we compressed only the reals or only the fakes. This changed the accuracy of **17 of 24 detectors by 5 points or more, up to 31 points**. Different detector families react in opposite directions: 16 detectors treat compression as a sign of "real", our six CLIP models treat it as a sign of "fake". Shrinking one class matters much less. See Figure 2 and Table 2.
3. **The overall detector order is stable, but the order among the strongest detectors is not.** Over all 24 detectors the order on clean and leaky sets agrees strongly (0.83). Among the 9 strongest detectors it does not (0.27, interval 0.03 to 0.63). Some published-style claims flip: Forensics Adapter beats a frozen-CLIP probe by 15.6 points on clean sets but loses by 3.6 on leaky ones. See Table 3.
4. **Matching the resolution and compression helps only partly.** It changes single-set scores by many points (up to 35) but leaves the detector order nearly unchanged (0.86 to 0.97), and it cannot remove the shortcut when fakes and reals come from different sources. Even DeepSpeak, where fakes are generated from the same people, is not clean (0.72 to 0.90 after matching).
5. **Two training ideas did not deliver what they seemed to.** *Removing identity or compression information from the features* appeared to help, but erasing a random concept or shuffled identity helped equally, so it was not the cause (Table 5). *Reconstruction images as extra fakes* help on synthesis and editing sets, do nothing on face-swap and reenactment sets, and cost about 2 points on WildDeepfake (Table 4).

![Figure 1](brief_figs/fig1_leak.png)

![Figure 2](brief_figs/fig2_inject.png)

## 4. Tables

**Table 1. How much of each test set can be solved without the face** (0.5 = nothing; 0.7 or more = shortcut).

| test set | type | leak: face-free classifier AUROC | border-only probe |
|---|---|---|---|
| Celeb-DF | face-swap | 0.48 | 0.46 |
| DFDCP | face-swap | 0.50 | 0.50 |
| DFD | face-swap | 0.55 | 0.49 |
| DFDC | face-swap | 0.64 | 0.53 |
| DF40 fsgan | face-swap | 0.69 | 0.60 |
| DF40 deepfacelab | face-swap | 0.69 | 0.44 |
| DF40 inswap | face-swap | 0.74 | 0.64 |
| DF40 facedancer | face-swap | 0.82 | 0.71 |
| DF40 sadtalker | reenactment | 0.82 | 0.79 |
| DF40 lia | reenactment | 0.83 | 0.72 |
| DF40 simswap | face-swap | 0.84 | 0.77 |
| DF40 blendface | face-swap | 0.84 | 0.77 |
| DF40 wav2lip | reenactment | 0.85 | 0.78 |
| DF40 DiT | synthesis | 0.85 | 0.72 |
| DF40 whichfaceisreal | synthesis | 0.86 | 0.78 |
| WildDeepfake | in the wild | 0.88 | 0.79 |
| DF40 SiT | synthesis | 0.88 | 0.77 |
| DeepSpeak v2 (subset) | in the wild | 0.88 | 0.80 |
| DF40 heygen | reenactment | 0.90 | 0.88 |
| DF40 uniface | face-swap | 0.91 | 0.81 |
| DF40 tpsm | reenactment | 0.94 | 0.90 |
| DF40 StyleGANXL | synthesis | 0.95 | 0.81 |
| DF40 StyleGAN3 | synthesis | 0.96 | 0.75 |
| DF40 fomm | reenactment | 0.96 | 0.89 |
| DF40 pixart | synthesis | 0.98 | 0.95 |
| DF40 MidJourney | synthesis | 0.99 | 0.96 |
| DF40 sd2.1 | synthesis | 0.99 | 0.98 |
| DF40 e4e | editing | 1.00 | 0.98 |
| DF40 CollabDiff | editing | 1.00 | 0.98 |
| DF40 styleclip | editing | 1.00 | 0.99 |

**Table 2. What happens when only one class is JPEG-compressed** (change in AUROC points, mean of Celeb-DF, DFDCP, DFD, DFDC).

| detector | accuracy on clean sets | only reals compressed | only fakes compressed | verdict |
|---|---|---|---|---|
| B16 A2 (12ep) | 0.829 | -13.0 | +4.1 | reads compression as FAKE |
| B16 A2f (12ep) | 0.825 | -12.7 | +4.1 | reads compression as FAKE |
| B16 A1 (12ep) | 0.846 | -12.2 | +3.5 | reads compression as FAKE |
| L14 A2 recon | 0.908 | -8.8 | +2.9 | reads compression as FAKE |
| B16 A1 (90ep) | 0.859 | -6.0 | +0.3 | reads compression as FAKE |
| L14 A1 | 0.908 | -5.0 | +0.6 | reads compression as FAKE |
| DFB spsl | 0.743 | -2.8 | -2.8 | not affected |
| DFB meso4 | 0.486 | +0.8 | -0.8 | not affected |
| UnivFD kNN | 0.625 | +1.5 | -5.6 | reads compression as REAL |
| DFB cnnaug | 0.575 | +3.6 | -4.6 | reads compression as REAL |
| Effort | 0.888 | -0.7 | -9.0 | reads compression as REAL |
| Forensics Adapter | 0.915 | +1.9 | -8.4 | reads compression as REAL |
| SBI | 0.824 | +2.8 | -8.6 | reads compression as REAL |
| DFB meso4incep | 0.678 | +6.9 | -10.2 | reads compression as REAL |
| DFB effnb4 | 0.725 | +6.9 | -15.5 | reads compression as REAL |
| DFB core | 0.764 | +9.7 | -17.0 | reads compression as REAL |
| DFB ucf | 0.747 | +10.1 | -17.1 | reads compression as REAL |
| DFB ffd | 0.744 | +10.6 | -18.4 | reads compression as REAL |
| DFB f3net | 0.742 | +11.3 | -22.8 | reads compression as REAL |
| DFB capsule | 0.684 | +13.3 | -21.1 | reads compression as REAL |
| DFB srm | 0.747 | +11.5 | -24.0 | reads compression as REAL |
| Xception (DFB-ckpt) | 0.770 | +12.3 | -26.2 | reads compression as REAL |
| DFB recce | 0.750 | +16.1 | -32.7 | reads compression as REAL |
| UnivFD linear | 0.747 | +19.1 | -42.1 | reads compression as REAL |

**Table 3. Detector pairs whose winner depends on the type of test set** (AUROC points, A minus B).

| A vs B | on 6 clean sets | on 24 leaky sets |
|---|---|---|
| Forensics Adapter vs UnivFD linear | **+15.6** (wins 6 of 6) | **-3.6** |
| Effort vs Forensics Adapter | -1.6 | **+8.4** |
| ViT-L/14 baseline vs with reconstruction images | +0.7 | **-2.2** |
| SBI vs DeepfakeBench SRM | +5.7 | -4.7 |

**Table 4. Reconstruction images as extra fakes** (ViT-L/14, three seeds; change in AUROC points).

| type of test set | number of sets | average change | examples |
|---|---|---|---|
| editing | 3 | +10.3 | CollabDiff +20.0, StyleCLIP +8.9 |
| synthesis | 8 | +4.5 | WhichFaceIsReal +18.1, DiT +4.9 |
| face-swap | 11 | -0.7 | InSwapper -7.2, UniFace +2.8 |
| reenactment | 6 | -1.3 | Wav2Lip -7.7, TPSM +12.8 |
| in the wild | 2 | -1.9 | WildDeepfake -2.0, DeepSpeak -1.7 |

**Table 5. Erasing information from the features: the control that removed the effect** (accuracy on a reconstruction test set, ViT-B/16, three seeds).

| variant | AUROC |
|---|---|
| baseline | .577 |
| remove identity information | .626 |
| remove a **random** concept instead | .616 |
| remove **shuffled** identity instead | .626 |
| remove identity, but no reconstruction images | .575 |
| reconstruction images only | .625 |

The gain comes with the reconstruction images, not with removing identity.

## 5. What we did not achieve (honest limits)
- **No new detector and no accuracy record.** Our best model reproduces a published recipe (Celeb-DF .940 vs .960 published).
- **The only "clean" test sets are older face-swap sets.** We found no clean modern multi-generator set, so conclusions about the clean group apply to those older sets.
- **Two realistic recent datasets (Celeb-DF++, Deepfake-Eval-2024) were not obtainable.**
- Training uses FaceForensics++ only; 6 of the 24 detectors are our own training variants, so they are not independent; DF40 covers 24 of 40 methods in one domain.
- The closest competing paper (Pagon et al., June 2026) has not yet been read in full.

## 6. Status and next steps
All experiments are finished. Remaining: have a co-author recompute the main tables; read Pagon et al. and the DF40 resolution analysis in full; add more independent strong detectors; trim the draft to journal length.

## 7. Questions for the supervisor
1. Is an evaluation-and-analysis paper acceptable (strong Q2 journal), or should we aim for a method paper?
2. Is it worth about a week to add more independent detectors and a second training protocol, to try for Q1?
3. Which venue and deadline?
4. Any related audit papers we may have missed?
