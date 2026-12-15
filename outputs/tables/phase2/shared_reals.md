# Shared real images, videos and people across test sets (Phase 2.2)

scripts/81_shared_reals.py. FF++ FaceShifter shares its reals with ffpp_test (same manifest rows) and is not listed separately.

## 1. Identical images

151367 distinct crop files hashed (185367 set memberships).
- identical bytes: 2656 groups. Same image in both classes: 0 groups; same image under different file names: 656 groups; same image in more than one set: 2351 groups.
  - set combinations (top 12): df40_DiT;df40_SiT;df40_StyleGAN3;df40_StyleGANXL;df40_blendface;df40_e4e;df40_facedancer;df40_fomm;df40_fsgan;df40_inswap;df40_lia;df40_pixart;df40_sadtalker;df40_sd2.1;df40_simswap;df40_tpsm;df40_uniface;df40_wav2lip (2000); celebdf;celebdfpp (340); df40_CollabDiff;df40_styleclip (7); df40_simswap;df40_uniface (2); df40_blendface;df40_simswap;df40_uniface (1); df40_blendface;df40_wav2lip (1)
  - different file names, by set: celebdf;celebdfpp (340); dfd (240); wild (28); df40_fsgan (16); df40_CollabDiff;df40_styleclip (7); df40_StyleGANXL (6); df40_deepfacelab (5); df40_sadtalker (4); df40_wav2lip (2); df40_blendface (2); df40_simswap;df40_uniface (2); df40_blendface;df40_wav2lip (1)
- identical decoded pixels: 2656 groups. Same image in both classes: 0 groups; same image under different file names: 656 groups; same image in more than one set: 2351 groups.
  - set combinations (top 12): df40_DiT;df40_SiT;df40_StyleGAN3;df40_StyleGANXL;df40_blendface;df40_e4e;df40_facedancer;df40_fomm;df40_fsgan;df40_inswap;df40_lia;df40_pixart;df40_sadtalker;df40_sd2.1;df40_simswap;df40_tpsm;df40_uniface;df40_wav2lip (2000); celebdf;celebdfpp (340); df40_CollabDiff;df40_styleclip (7); df40_simswap;df40_uniface (2); df40_blendface;df40_simswap;df40_uniface (1); df40_blendface;df40_wav2lip (1)
  - different file names, by set: celebdf;celebdfpp (340); dfd (240); wild (28); df40_fsgan (16); df40_CollabDiff;df40_styleclip (7); df40_StyleGANXL (6); df40_deepfacelab (5); df40_sadtalker (4); df40_wav2lip (2); df40_blendface (2); df40_simswap;df40_uniface (2); df40_blendface;df40_wav2lip (1)

## 2. Shared Celeb-DF videos (from file names)

| A | B | videos in A | videos in B | shared |
|---|---|---|---|---|
| Celeb-DF test reals | DF40 shared Celeb-DF reals | 176 | 814 | 163 |
| Celeb-DF test reals | Celeb-DF++ reals | 176 | 173 | 173 |
| DF40 shared Celeb-DF reals | Celeb-DF++ reals | 814 | 173 | 161 |
| Celeb-DF test reals | source videos of DF40 face-swap/reenact fakes | 176 | 323 | 62 |

## 3. Near-duplicate real images (CLIP ViT-L/14 features)

Calibration (`clip_nn.csv`, below): the cosine between two frames of the same video has 5th percentile >= 0.938 in every calibration set; near-identical = cosine >= 0.97.

| calibration set | same video, median | same video, 5th pct | other videos of the set, median best match | 95th | 99th |
|---|---|---|---|---|---|
| celebdf | 0.979 | 0.952 | 0.868 | 0.949 | 0.968 |
| dfdc | 0.983 | 0.961 | 0.981 | 0.991 | 0.994 |
| dfd | 0.979 | 0.938 | 0.953 | 0.993 | 1.000 |
| deepspeak | 0.981 | 0.948 | 0.983 | 0.992 | 0.994 |
| ffpp_test | 0.982 | 0.958 | 0.865 | 0.913 | 0.942 |

Set pairs where at least 1% of A's real crops have a match in B at the same-video level (>= 0.938) or any near-identical match (excluding the DF40 sets that share the same files, which match at 1.0 by construction):

| A | B | A crops | share >= same-video level | share near-identical | median best cosine |
|---|---|---|---|---|---|
| celebdfpp | celebdf | 1351 | 0.998 | 0.917 | 0.990 |
| celebdf | celebdfpp | 5418 | 0.961 | 0.661 | 0.977 |
| celebdf | DF40 Celeb-DF reals (18 sets) | 5418 | 0.687 | 0.201 | 0.952 |
| celebdfpp | DF40 Celeb-DF reals (18 sets) | 1351 | 0.656 | 0.166 | 0.950 |
| DF40 Celeb-DF reals (18 sets) | celebdf | 2000 | 0.266 | 0.162 | 0.892 |
| DF40 Celeb-DF reals (18 sets) | celebdfpp | 2000 | 0.231 | 0.075 | 0.882 |
| dfdc | dfdcp | 25654 | 0.143 | 0.037 | 0.897 |
| dfdcp | dfdc | 5901 | 0.138 | 0.059 | 0.899 |
| df40_deepfacelab | wild | 1547 | 0.087 | 0.000 | 0.780 |
| df40_deepfacelab | DF40 Celeb-DF reals (18 sets) | 1547 | 0.082 | 0.000 | 0.792 |
| df40_deepfacelab | celebdf | 1547 | 0.024 | 0.000 | 0.774 |
| wild | df40_deepfacelab | 3370 | 0.018 | 0.000 | 0.807 |
| df40_MidJourney | df40_whichfaceisreal | 1000 | 0.014 | 0.005 | 0.840 |
| df40_whichfaceisreal | df40_MidJourney | 1000 | 0.014 | 0.005 | 0.832 |
| df40_CollabDiff | df40_styleclip | 1000 | 0.011 | 0.007 | 0.814 |
| df40_styleclip | df40_CollabDiff | 1000 | 0.010 | 0.007 | 0.811 |

Caveat: in DFDC, DFD and DeepSpeak the best match to a frame of ANOTHER video of the same set is already >= 0.95 (same actor, same room), so in those datasets a high CLIP cosine means 'same person and setting', not 'same video'. Sections 1 and 4 decide.

## 4. Same people across sets (ArcFace, real crops)

Share of A's sampled real crops (one per unit, up to 150) whose best match among B's crops has cosine >= 0.45. Diagonal: match to another unit of the same set. Rows/columns: test sets; 'DF40 Celeb-DF reals' stands for the 18 DF40 sets that share them. Only cells >= 0.05 are printed.

| A \ B | ffpp_test | celebdf | dfdcp | dfdc | dfd | wild | deepspeak | CollabDiff | MidJourney | deepfacelab | heygen | styleclip | whichfaceisreal | celebdfpp | DF40 Celeb-DF reals |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ffpp_test |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| celebdf |  | 0.47 |  |  |  |  |  |  |  |  |  |  |  | 0.90 | 0.57 |
| dfdcp |  |  | 1.00 | 0.08 |  |  |  |  |  |  |  |  |  |  |  |
| dfdc |  |  | 0.14 | 0.97 |  |  |  |  |  |  |  |  |  |  |  |
| dfd |  |  |  |  | 0.97 |  |  |  |  |  |  |  |  |  |  |
| wild |  |  |  |  |  | 0.80 |  |  |  |  |  |  |  |  |  |
| deepspeak |  |  |  |  |  |  | 0.93 |  |  |  |  |  |  |  |  |
| CollabDiff |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| MidJourney |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| deepfacelab |  | 0.06 |  |  |  | 0.20 |  |  |  | 0.49 |  | 0.08 |  | 0.06 | 0.06 |
| heygen |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| styleclip |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| whichfaceisreal |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| celebdfpp |  | 0.94 |  |  |  |  |  |  |  |  |  |  |  | 0.51 | 0.61 |
| DF40 Celeb-DF reals |  | 0.55 |  |  |  |  |  |  |  |  |  |  |  | 0.54 | 0.47 |

