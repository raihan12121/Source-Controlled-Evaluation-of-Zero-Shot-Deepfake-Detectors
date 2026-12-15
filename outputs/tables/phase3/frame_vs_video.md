# Phase 3.2: frame- vs video-level AUROC (scripts/86)

Main study, 30 sets x 24 detectors (720 cells; 11 image sets have one crop per 'video', so frame = video there).

## Video sets: video minus frame AUROC (points)

- cells: 456; mean +2.68; median +2.58; 5th-95th percentile -0.15 to +6.53; min -3.65; max +8.67
- cells where video < frame: 30

Per video set: detector ranking under the two units

| set              |   mean_diff |   spearman_frame_vs_video |   kendall | best_frame        | best_video        |
|:-----------------|------------:|--------------------------:|----------:|:------------------|:------------------|
| celebdf          |        5.44 |                     0.981 |     0.913 | Forensics Adapter | L14 A2 recon      |
| dfdcp            |        2.89 |                     0.993 |     0.964 | Forensics Adapter | Forensics Adapter |
| dfdc             |        3.92 |                     0.998 |     0.986 | L14 A1            | L14 A1            |
| dfd              |        3.97 |                     0.987 |     0.928 | L14 A1            | L14 A1            |
| wild             |        6.04 |                     0.934 |     0.831 | B16 A2 (12ep)     | L14 A1            |
| deepspeak        |        1.48 |                     0.983 |     0.928 | Forensics Adapter | L14 A1            |
| df40_deepfacelab |        3.9  |                     0.99  |     0.935 | L14 A1            | L14 A1            |
| df40_heygen      |        2.01 |                     0.987 |     0.935 | B16 A2f (12ep)    | B16 A2f (12ep)    |
| df40_sadtalker   |       -0.23 |                     0.961 |     0.841 | DFB meso4incep    | DFB meso4incep    |
| df40_simswap     |        1.76 |                     0.998 |     0.986 | L14 A2 recon      | L14 A2 recon      |
| df40_blendface   |        2.4  |                     0.99  |     0.949 | L14 A1            | L14 A1            |
| df40_facedancer  |        2.43 |                     0.997 |     0.971 | Effort            | Effort            |
| df40_fsgan       |        2.16 |                     0.975 |     0.913 | L14 A1            | L14 A1            |
| df40_inswap      |        3    |                     0.965 |     0.884 | Forensics Adapter | Forensics Adapter |
| df40_uniface     |        2.45 |                     0.996 |     0.971 | L14 A2 recon      | L14 A2 recon      |
| df40_fomm        |        2.77 |                     0.989 |     0.942 | L14 A1            | L14 A1            |
| df40_lia         |        2.15 |                     0.994 |     0.957 | L14 A2 recon      | B16 A2f (12ep)    |
| df40_tpsm        |        0.7  |                     0.917 |     0.783 | L14 A2 recon      | L14 A2 recon      |
| df40_wav2lip     |        1.67 |                     0.986 |     0.92  | DFB recce         | DFB recce         |

## Mean over all 30 sets per detector

Spearman of the detector means, frame vs video: 0.993; Kendall 0.964.

| detector            |   frame |   video |   diff_points |
|:--------------------|--------:|--------:|--------------:|
| L14 A2 recon        |   0.827 |   0.849 |         2.2   |
| Effort              |   0.818 |   0.833 |         1.517 |
| L14 A1              |   0.812 |   0.833 |         2.036 |
| B16 A2f (12ep)      |   0.753 |   0.778 |         2.498 |
| B16 A1 (90ep)       |   0.751 |   0.777 |         2.549 |
| B16 A2 (12ep)       |   0.748 |   0.774 |         2.61  |
| Forensics Adapter   |   0.748 |   0.768 |         2.02  |
| UnivFD linear       |   0.752 |   0.766 |         1.411 |
| B16 A1 (12ep)       |   0.733 |   0.76  |         2.602 |
| DFB srm             |   0.689 |   0.703 |         1.427 |
| DFB ucf             |   0.688 |   0.7   |         1.226 |
| Xception (DFB-ckpt) |   0.682 |   0.698 |         1.635 |
| DFB recce           |   0.68  |   0.695 |         1.442 |
| DFB core            |   0.673 |   0.693 |         1.99  |
| SBI                 |   0.659 |   0.678 |         1.829 |
| DFB effnb4          |   0.656 |   0.672 |         1.63  |
| DFB ffd             |   0.655 |   0.669 |         1.4   |
| DFB f3net           |   0.653 |   0.668 |         1.553 |
| DFB spsl            |   0.642 |   0.659 |         1.757 |
| DFB capsule         |   0.646 |   0.657 |         1.107 |
| UnivFD kNN          |   0.625 |   0.637 |         1.183 |
| DFB meso4incep      |   0.596 |   0.61  |         1.422 |
| DFB cnnaug          |   0.58  |   0.593 |         1.285 |
| DFB meso4           |   0.53  |   0.534 |         0.402 |

