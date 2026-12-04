# Leak-controlled re-scoring (Section 5.7) with intervals (B = 2000, R = 1000, 5 extra matchings)

21 leak-controlled sets in 8 source clusters. Clean (leak < 0.70): v1 6 sets (celebdf, dfdcp, dfdc, dfd, df40_deepfacelab, df40_fsgan); v2 6 sets (celebdf, dfdcp, dfdc, dfd, df40_sadtalker, df40_fsgan); m61 5 sets (celebdf, dfdc, dfd, df40_fsgan, df40_inswap). v1 = Table 1 probe, v2 = grouped probe (72), m61 = probe of 61 on this sample before matching (the paper's split).
Interval = two-stage BCa (clusters, then source units within set; matching held fixed). 'within-set' = stage 2 only (sets fixed). 'other matchings' = range of the point estimate over 5 re-run matchings (no bootstrap). Changes in AUROC points.

## frame-level AUROC

**Mean change matched minus unmatched (22 detectors of the paper):**

- mean over detectors: -0.73 [-4.14, +0.24] | within-set [-1.15, -0.30] | LOCO -1.14 to -0.28 | other matchings -0.93 to -0.67
- largest |change| of any detector: +1.62 [+0.64, +2.60] | within-set [+1.16, +2.31] | LOCO +1.30 to +2.45 | other matchings +1.59 to +1.95

| detector | change [95% CI] | within-set | LOCO | other matchings |
|---|---|---|---|---|
| L14 A1 | +0.03 [-1.83, +2.27] | [-0.47, +0.54] | -0.26 to +0.66 | -0.11 to +0.10 |
| L14 A2 recon | -0.07 [-3.06, +2.08] | [-0.56, +0.45] | -0.46 to +0.38 | -0.25 to -0.09 |
| B16 A1 (90ep) | -0.56 [-2.65, +0.97] | [-1.20, +0.07] | -0.80 to -0.25 | -0.67 to -0.37 |
| B16 A1 (12ep) | -0.58 [-3.05, +1.51] | [-1.19, +0.01] | -0.85 to -0.14 | -0.79 to -0.47 |
| B16 A2 (12ep) | -1.13 [-3.66, +1.10] | [-1.76, -0.54] | -1.47 to -0.73 | -1.37 to -1.04 |
| B16 A2f (12ep) | -0.98 [-3.31, +1.60] | [-1.58, -0.41] | -1.38 to -0.55 | -1.17 to -0.88 |
| Effort | -0.13 [-3.22, +2.12] | [-0.72, +0.45] | -0.51 to +0.35 | -0.55 to -0.11 |
| Forensics Adapter | -0.06 [-2.83, +1.16] | [-0.72, +0.58] | -0.91 to +0.43 | -0.50 to -0.14 |
| SBI | -1.27 [-2.97, +0.74] | [-1.96, -0.59] | -1.46 to -0.23 | -1.48 to -1.14 |
| Xception (DFB-ckpt) | -1.13 [-5.06, +0.23] | [-1.79, -0.41] | -2.05 to -0.52 | -1.47 to -1.12 |
| UnivFD linear | -1.72 [-4.71, +1.02] | [-2.37, -1.12] | -2.06 to -0.49 | -2.13 to -1.80 |
| UnivFD kNN | -0.43 [-1.47, +0.35] | [-1.11, +0.27] | -0.49 to -0.35 | -0.80 to -0.28 |
| DFB ucf | -0.72 [-4.19, +0.58] | [-1.40, -0.07] | -2.08 to -0.15 | -0.81 to -0.63 |
| DFB srm | -1.43 [-4.51, +0.01] | [-2.13, -0.71] | -2.25 to -1.01 | -1.70 to -1.30 |
| DFB spsl | -0.32 [-3.29, +0.52] | [-0.98, +0.37] | -0.42 to -0.04 | -0.71 to -0.26 |
| DFB f3net | -1.09 [-4.79, +0.37] | [-1.77, -0.31] | -1.38 to -0.63 | -1.40 to -1.14 |
| DFB core | -1.12 [-3.97, +0.01] | [-1.80, -0.46] | -2.45 to -0.66 | -1.47 to -1.15 |
| DFB recce | -1.62 [-3.99, -0.50] | [-2.26, -0.91] | -2.13 to -1.30 | -1.95 to -1.59 |
| DFB effnb4 | -1.44 [-6.06, +0.33] | [-2.11, -0.73] | -1.71 to -0.88 | -1.76 to -1.34 |
| DFB capsule | -0.40 [-2.49, +0.81] | [-1.16, +0.30] | -1.92 to -0.08 | -0.58 to -0.23 |
| DFB ffd | -0.19 [-3.10, +1.16] | [-0.89, +0.54] | -1.78 to +0.29 | -0.55 to -0.36 |
| DFB cnnaug | -0.45 [-5.02, +0.97] | [-1.17, +0.28] | -1.97 to +0.29 | -0.65 to -0.28 |
| DFB meso4 | -0.14 [-3.74, +1.49] | [-0.97, +0.61] | -1.29 to +0.44 | -0.18 to +0.15 |
| DFB meso4incep | -1.16 [-5.39, +0.90] | [-1.84, -0.46] | -2.05 to -0.53 | -1.13 to -0.89 |

**Rank agreement clean vs leaky (v1 labels), Spearman:**

- all22, unmatched: +0.88 [+0.56, +0.94] | within-set [+0.85, +0.91] | LOCO +0.78 to +0.90 | other matchings +0.88 to +0.88
- all22, matched: +0.89 [+0.85, +0.96] | within-set [+0.82, +0.91] | LOCO +0.82 to +0.90 | other matchings +0.88 to +0.90
- all24, unmatched: +0.84 [+0.50, +0.91] | within-set [+0.78, +0.89] | LOCO +0.74 to +0.88 | other matchings +0.84 to +0.84
- all24, matched: +0.86 [+0.82, +0.95] | within-set [+0.77, +0.89] | LOCO +0.77 to +0.88 | other matchings +0.85 to +0.87
- top9, unmatched: +0.77 [-0.10, +0.97] | within-set [+0.63, +0.92] | LOCO +0.57 to +0.92 | other matchings +0.77 to +0.77
- top9, matched: +0.90 [+0.60, +1.00] | within-set [+0.77, +0.97] | LOCO +0.47 to +0.97 | other matchings +0.85 to +0.95

**Head-to-head on leaky sets (v1 labels), AUROC points:**

- Forensics Adapter - Effort, unmatched: -6.1 [-23.1, +3.2] | within-set [-6.9, -5.3] | LOCO -8.6 to -4.5 | other matchings -6.1 to -6.1
- Forensics Adapter - Effort, matched: -6.0 [-19.3, +1.6] | within-set [-7.1, -4.9] | LOCO -10.6 to -4.3 | other matchings -6.3 to -5.7
- Forensics Adapter - Effort, shift: +0.1 [-3.1, +2.1] | within-set [-0.6, +0.9] | LOCO -1.9 to +0.5 | other matchings -0.2 to +0.4
- L14 A1 - L14 A2 recon, unmatched: -0.8 [-11.5, +2.3] | within-set [-1.2, -0.3] | LOCO -5.1 to +0.5 | other matchings -0.8 to -0.8
- L14 A1 - L14 A2 recon, matched: -0.6 [-9.7, +3.7] | within-set [-1.2, -0.0] | LOCO -3.8 to +0.4 | other matchings -0.6 to -0.5
- L14 A1 - L14 A2 recon, shift: +0.1 [-2.2, +2.7] | within-set [-0.3, +0.6] | LOCO -0.1 to +1.3 | other matchings +0.2 to +0.3
- SBI - DFB srm, unmatched: -4.8 [-10.5, -0.8] | within-set [-5.9, -3.6] | LOCO -8.4 to -4.2 | other matchings -4.8 to -4.8
- SBI - DFB srm, matched: -4.6 [-10.8, +0.9] | within-set [-6.1, -3.0] | LOCO -5.0 to -3.5 | other matchings -4.7 to -4.0
- SBI - DFB srm, shift: +0.2 [-1.9, +6.9] | within-set [-0.9, +1.3] | LOCO -0.4 to +4.9 | other matchings +0.1 to +0.8
- Forensics Adapter - L14 A1, unmatched: -5.7 [-7.4, +0.7] | within-set [-6.6, -4.9] | LOCO -6.3 to -0.7 | other matchings -5.7 to -5.7
- Forensics Adapter - L14 A1, matched: -5.8 [-9.8, -2.0] | within-set [-6.9, -4.7] | LOCO -6.2 to -4.0 | other matchings -6.2 to -6.0
- Forensics Adapter - L14 A1, shift: -0.1 [-3.9, +1.4] | within-set [-0.8, +0.7] | LOCO -3.2 to +0.2 | other matchings -0.5 to -0.2
- Effort - L14 A1, unmatched: +0.4 [-6.8, +18.6] | within-set [-0.4, +1.2] | LOCO -1.7 to +7.9 | other matchings +0.4 to +0.4
- Effort - L14 A1, matched: +0.2 [-6.6, +17.2] | within-set [-0.9, +1.3] | LOCO -1.8 to +6.6 | other matchings -0.2 to +0.2
- Effort - L14 A1, shift: -0.2 [-2.7, +2.1] | within-set [-0.9, +0.5] | LOCO -1.3 to +0.0 | other matchings -0.7 to -0.2

**Rank agreement clean vs leaky (v2 labels), Spearman:**

- all22, unmatched: +0.93 [+0.67, +0.98] | within-set [+0.90, +0.96] | LOCO +0.89 to +0.97 | other matchings +0.93 to +0.93
- all22, matched: +0.93 [+0.79, +0.98] | within-set [+0.88, +0.96] | LOCO +0.89 to +0.98 | other matchings +0.94 to +0.95
- all24, unmatched: +0.87 [+0.62, +0.95] | within-set [+0.83, +0.93] | LOCO +0.84 to +0.91 | other matchings +0.87 to +0.87
- all24, matched: +0.90 [+0.78, +0.97] | within-set [+0.83, +0.94] | LOCO +0.82 to +0.93 | other matchings +0.90 to +0.92
- top9, unmatched: +0.80 [+0.42, +0.98] | within-set [+0.68, +0.88] | LOCO +0.65 to +0.92 | other matchings +0.80 to +0.80
- top9, matched: +0.83 [+0.28, +0.98] | within-set [+0.78, +0.93] | LOCO +0.62 to +0.93 | other matchings +0.85 to +0.92

**Head-to-head on leaky sets (v2 labels), AUROC points:**

- Forensics Adapter - Effort, unmatched: -6.3 [-20.2, -0.6] | within-set [-7.1, -5.5] | LOCO -7.4 to -4.8 | other matchings -6.3 to -6.3
- Forensics Adapter - Effort, matched: -6.2 [-16.6, -0.8] | within-set [-7.3, -5.1] | LOCO -8.6 to -4.5 | other matchings -6.6 to -6.0
- Forensics Adapter - Effort, shift: +0.2 [-2.4, +1.6] | within-set [-0.6, +0.9] | LOCO -1.2 to +0.6 | other matchings -0.3 to +0.4
- L14 A1 - L14 A2 recon, unmatched: -1.1 [-8.6, +2.3] | within-set [-1.5, -0.7] | LOCO -3.2 to +0.1 | other matchings -1.1 to -1.1
- L14 A1 - L14 A2 recon, matched: -0.8 [-7.8, +2.5] | within-set [-1.4, -0.3] | LOCO -2.2 to +0.2 | other matchings -0.8 to -0.7
- L14 A1 - L14 A2 recon, shift: +0.3 [-1.3, +2.1] | within-set [-0.1, +0.7] | LOCO +0.1 to +1.0 | other matchings +0.3 to +0.4
- SBI - DFB srm, unmatched: -3.2 [-9.0, +2.3] | within-set [-4.4, -2.0] | LOCO -4.5 to -2.5 | other matchings -3.2 to -3.2
- SBI - DFB srm, matched: -2.9 [-7.8, +2.5] | within-set [-4.5, -1.3] | LOCO -3.6 to -1.0 | other matchings -3.1 to -2.3
- SBI - DFB srm, shift: +0.3 [-1.8, +5.5] | within-set [-0.9, +1.3] | LOCO -0.4 to +3.5 | other matchings +0.1 to +0.9
- Forensics Adapter - L14 A1, unmatched: -5.8 [-7.5, -0.6] | within-set [-6.6, -5.0] | LOCO -6.3 to -1.7 | other matchings -5.8 to -5.8
- Forensics Adapter - L14 A1, matched: -6.0 [-8.5, -2.9] | within-set [-7.2, -5.1] | LOCO -6.4 to -4.2 | other matchings -6.4 to -6.3
- Forensics Adapter - L14 A1, shift: -0.3 [-3.0, +1.1] | within-set [-1.0, +0.5] | LOCO -2.5 to -0.0 | other matchings -0.7 to -0.5
- Effort - L14 A1, unmatched: +0.6 [-4.5, +14.4] | within-set [-0.2, +1.3] | LOCO -1.6 to +5.7 | other matchings +0.6 to +0.6
- Effort - L14 A1, matched: +0.1 [-4.7, +12.9] | within-set [-0.9, +1.1] | LOCO -1.9 to +4.4 | other matchings -0.3 to +0.2
- Effort - L14 A1, shift: -0.4 [-2.3, +1.3] | within-set [-1.1, +0.2] | LOCO -1.3 to -0.2 | other matchings -0.9 to -0.4

**Rank agreement clean vs leaky (m61 labels), Spearman:**

- all22, unmatched: +0.94 [+0.75, +0.98] | within-set [+0.92, +0.98] | LOCO +0.93 to +0.97 | other matchings +0.94 to +0.94
- all22, matched: +0.93 [+0.81, +0.97] | within-set [+0.89, +0.97] | LOCO +0.91 to +0.97 | other matchings +0.92 to +0.95
- all24, unmatched: +0.93 [+0.82, +0.98] | within-set [+0.90, +0.97] | LOCO +0.89 to +0.96 | other matchings +0.93 to +0.93
- all24, matched: +0.92 [+0.82, +0.97] | within-set [+0.87, +0.97] | LOCO +0.88 to +0.96 | other matchings +0.91 to +0.94
- top9, unmatched: +0.80 [+0.47, +0.95] | within-set [+0.72, +0.88] | LOCO +0.75 to +0.88 | other matchings +0.80 to +0.80
- top9, matched: +0.83 [+0.37, +0.93] | within-set [+0.77, +0.92] | LOCO +0.80 to +0.92 | other matchings +0.83 to +0.88

**Head-to-head on leaky sets (m61 labels), AUROC points:**

- Forensics Adapter - Effort, unmatched: -5.6 [-15.6, +1.0] | within-set [-6.4, -4.8] | LOCO -6.4 to -4.1 | other matchings -5.6 to -5.6
- Forensics Adapter - Effort, matched: -5.6 [-19.4, -1.8] | within-set [-6.7, -4.5] | LOCO -6.2 to -4.0 | other matchings -5.8 to -5.3
- Forensics Adapter - Effort, shift: +0.1 [-2.2, +1.3] | within-set [-0.8, +0.8] | LOCO -1.3 to +0.4 | other matchings -0.2 to +0.3
- L14 A1 - L14 A2 recon, unmatched: -0.9 [-8.2, +1.8] | within-set [-1.3, -0.4] | LOCO -2.3 to +0.2 | other matchings -0.9 to -0.9
- L14 A1 - L14 A2 recon, matched: -0.8 [-8.1, +1.6] | within-set [-1.3, -0.2] | LOCO -1.5 to +0.2 | other matchings -0.7 to -0.6
- L14 A1 - L14 A2 recon, shift: +0.1 [-0.9, +1.7] | within-set [-0.3, +0.5] | LOCO -0.1 to +0.9 | other matchings +0.2 to +0.3
- SBI - DFB srm, unmatched: -3.0 [-7.4, +3.9] | within-set [-4.1, -1.8] | LOCO -3.8 to -1.6 | other matchings -3.0 to -3.0
- SBI - DFB srm, matched: -2.8 [-6.6, +4.5] | within-set [-4.3, -1.2] | LOCO -3.7 to +1.4 | other matchings -3.0 to -2.3
- SBI - DFB srm, shift: +0.1 [-1.8, +4.5] | within-set [-1.0, +1.2] | LOCO -0.5 to +2.9 | other matchings -0.0 to +0.6
- Forensics Adapter - L14 A1, unmatched: -5.4 [-7.7, +0.9] | within-set [-6.3, -4.6] | LOCO -6.1 to -0.4 | other matchings -5.4 to -5.4
- Forensics Adapter - L14 A1, matched: -5.6 [-7.8, -1.1] | within-set [-6.7, -4.5] | LOCO -6.2 to -2.6 | other matchings -6.0 to -5.7
- Forensics Adapter - L14 A1, shift: -0.1 [-2.8, +1.2] | within-set [-0.9, +0.6] | LOCO -2.2 to +0.1 | other matchings -0.5 to -0.3
- Effort - L14 A1, unmatched: +0.2 [-3.4, +12.0] | within-set [-0.6, +1.0] | LOCO -1.9 to +4.5 | other matchings +0.2 to +0.2
- Effort - L14 A1, matched: +0.0 [-3.8, +10.9] | within-set [-1.1, +1.1] | LOCO -1.9 to +3.6 | other matchings -0.5 to -0.1
- Effort - L14 A1, shift: -0.2 [-1.8, +1.0] | within-set [-0.8, +0.5] | LOCO -0.9 to +0.1 | other matchings -0.6 to -0.2

## video-level AUROC

**Mean change matched minus unmatched (22 detectors of the paper):**

- mean over detectors: -0.84 [-1.64, +0.06] | within-set [-1.16, -0.47] | LOCO -0.99 to -0.42 | other matchings -1.07 to -0.76
- largest |change| of any detector: +1.55 [+0.71, +2.07] | within-set [+1.28, +2.23] | LOCO +1.32 to +1.74 | other matchings +1.48 to +1.79

| detector | change [95% CI] | within-set | LOCO | other matchings |
|---|---|---|---|---|
| L14 A1 | -0.69 [-1.54, +0.93] | [-1.12, -0.26] | -1.01 to +0.19 | -0.98 to -0.52 |
| L14 A2 recon | -0.69 [-1.42, +0.45] | [-1.13, -0.24] | -0.85 to +0.04 | -1.06 to -0.69 |
| B16 A1 (90ep) | -1.38 [-2.40, -0.42] | [-1.95, -0.81] | -1.52 to -0.77 | -1.43 to -1.11 |
| B16 A1 (12ep) | -1.22 [-2.21, +0.37] | [-1.73, -0.68] | -1.48 to -0.20 | -1.25 to -0.87 |
| B16 A2 (12ep) | -1.55 [-2.53, -0.05] | [-2.06, -1.00] | -1.74 to -0.59 | -1.69 to -1.32 |
| B16 A2f (12ep) | -1.46 [-2.38, -0.05] | [-1.98, -0.91] | -1.66 to -0.56 | -1.55 to -1.23 |
| Effort | -0.41 [-1.37, +0.86] | [-0.91, +0.12] | -0.61 to +0.19 | -0.91 to -0.39 |
| Forensics Adapter | -0.40 [-1.27, +0.64] | [-0.99, +0.14] | -0.58 to -0.02 | -0.95 to -0.37 |
| SBI | -1.53 [-2.74, +1.10] | [-2.20, -0.86] | -1.73 to +0.65 | -1.76 to -1.43 |
| Xception (DFB-ckpt) | -0.76 [-3.21, +0.18] | [-1.42, -0.09] | -0.89 to -0.47 | -1.23 to -0.73 |
| UnivFD linear | -1.83 [-3.07, +0.12] | [-2.38, -1.29] | -2.03 to -0.49 | -2.39 to -1.86 |
| UnivFD kNN | -0.79 [-1.91, -0.03] | [-1.42, -0.10] | -0.87 to -0.57 | -1.12 to -0.50 |
| DFB ucf | -0.75 [-1.96, +0.24] | [-1.38, -0.13] | -0.89 to -0.60 | -1.08 to -0.61 |
| DFB srm | -1.06 [-2.32, -0.09] | [-1.72, -0.34] | -1.18 to -0.87 | -1.43 to -0.86 |
| DFB spsl | -0.42 [-1.47, +0.37] | [-1.02, +0.24] | -0.52 to +0.01 | -1.00 to -0.14 |
| DFB f3net | -1.21 [-2.39, +0.57] | [-1.87, -0.54] | -1.52 to +0.04 | -1.49 to -1.12 |
| DFB core | -0.76 [-1.66, +0.03] | [-1.37, -0.12] | -1.02 to -0.65 | -1.24 to -0.88 |
| DFB recce | -1.12 [-2.29, -0.23] | [-1.76, -0.45] | -1.22 to -0.80 | -1.79 to -1.09 |
| DFB effnb4 | -1.03 [-2.13, +0.77] | [-1.65, -0.37] | -1.28 to +0.20 | -1.39 to -1.04 |
| DFB capsule | -0.29 [-1.77, +0.66] | [-0.94, +0.36] | -1.32 to -0.09 | -0.55 to -0.09 |
| DFB ffd | -0.28 [-1.73, +0.77] | [-0.93, +0.36] | -0.96 to -0.03 | -0.85 to -0.33 |
| DFB cnnaug | -0.48 [-2.29, +0.51] | [-1.14, +0.20] | -0.65 to -0.25 | -0.61 to -0.18 |
| DFB meso4 | -0.17 [-1.37, +0.74] | [-0.78, +0.40] | -0.89 to -0.02 | -0.26 to +0.04 |
| DFB meso4incep | -0.74 [-2.50, +1.57] | [-1.43, -0.05] | -1.05 to -0.40 | -0.79 to -0.40 |

**Rank agreement clean vs leaky (v1 labels), Spearman:**

- all22, unmatched: +0.88 [+0.68, +0.94] | within-set [+0.84, +0.91] | LOCO +0.84 to +0.89 | other matchings +0.88 to +0.88
- all22, matched: +0.85 [+0.57, +0.91] | within-set [+0.82, +0.90] | LOCO +0.85 to +0.87 | other matchings +0.86 to +0.87
- all24, unmatched: +0.86 [+0.69, +0.92] | within-set [+0.80, +0.90] | LOCO +0.81 to +0.89 | other matchings +0.86 to +0.86
- all24, matched: +0.84 [+0.53, +0.90] | within-set [+0.79, +0.89] | LOCO +0.83 to +0.86 | other matchings +0.84 to +0.85
- top9, unmatched: +0.87 [+0.67, +0.98] | within-set [+0.62, +0.92] | LOCO +0.70 to +0.90 | other matchings +0.87 to +0.87
- top9, matched: +0.87 [+0.47, +0.98] | within-set [+0.77, +0.95] | LOCO +0.70 to +0.93 | other matchings +0.87 to +0.92

**Head-to-head on leaky sets (v1 labels), AUROC points:**

- Forensics Adapter - Effort, unmatched: -5.7 [-23.9, +3.7] | within-set [-6.7, -4.9] | LOCO -7.9 to -4.1 | other matchings -5.7 to -5.7
- Forensics Adapter - Effort, matched: -5.6 [-23.5, +4.1] | within-set [-6.8, -4.6] | LOCO -7.8 to -3.9 | other matchings -5.8 to -5.2
- Forensics Adapter - Effort, shift: +0.1 [-1.3, +2.0] | within-set [-0.6, +0.9] | LOCO -0.0 to +0.2 | other matchings -0.1 to +0.6
- L14 A1 - L14 A2 recon, unmatched: -0.8 [-11.4, +3.0] | within-set [-1.3, -0.3] | LOCO -4.7 to +0.4 | other matchings -0.8 to -0.8
- L14 A1 - L14 A2 recon, matched: -0.8 [-9.8, +2.7] | within-set [-1.4, -0.2] | LOCO -4.3 to +0.2 | other matchings -0.8 to -0.5
- L14 A1 - L14 A2 recon, shift: -0.0 [-1.7, +2.0] | within-set [-0.4, +0.4] | LOCO -0.2 to +0.4 | other matchings +0.0 to +0.3
- SBI - DFB srm, unmatched: -4.4 [-11.2, +1.0] | within-set [-5.7, -3.1] | LOCO -8.2 to -3.8 | other matchings -4.4 to -4.4
- SBI - DFB srm, matched: -5.0 [-9.8, +0.7] | within-set [-6.6, -3.4] | LOCO -5.5 to -4.5 | other matchings -5.2 to -4.5
- SBI - DFB srm, shift: -0.6 [-2.6, +4.3] | within-set [-1.8, +0.4] | LOCO -1.0 to +3.2 | other matchings -0.9 to -0.1
- Forensics Adapter - L14 A1, unmatched: -5.9 [-7.7, +0.3] | within-set [-6.8, -5.1] | LOCO -6.5 to -1.5 | other matchings -5.9 to -5.9
- Forensics Adapter - L14 A1, matched: -5.4 [-7.4, -0.3] | within-set [-6.6, -4.4] | LOCO -5.8 to -1.7 | other matchings -5.8 to -5.5
- Forensics Adapter - L14 A1, shift: +0.5 [-1.1, +2.5] | within-set [-0.2, +1.2] | LOCO -0.2 to +0.7 | other matchings +0.1 to +0.5
- Effort - L14 A1, unmatched: -0.2 [-8.9, +18.3] | within-set [-1.1, +0.7] | LOCO -2.4 to +6.4 | other matchings -0.2 to -0.2
- Effort - L14 A1, matched: +0.2 [-7.2, +17.3] | within-set [-0.9, +1.3] | LOCO -1.9 to +6.1 | other matchings -0.4 to +0.1
- Effort - L14 A1, shift: +0.4 [-1.6, +3.3] | within-set [-0.4, +1.1] | LOCO -0.3 to +0.5 | other matchings -0.2 to +0.3

**Rank agreement clean vs leaky (v2 labels), Spearman:**

- all22, unmatched: +0.92 [+0.75, +0.97] | within-set [+0.88, +0.95] | LOCO +0.90 to +0.97 | other matchings +0.92 to +0.92
- all22, matched: +0.92 [+0.73, +0.98] | within-set [+0.87, +0.95] | LOCO +0.90 to +0.97 | other matchings +0.92 to +0.93
- all24, unmatched: +0.89 [+0.77, +0.96] | within-set [+0.84, +0.94] | LOCO +0.86 to +0.93 | other matchings +0.89 to +0.89
- all24, matched: +0.89 [+0.55, +0.95] | within-set [+0.85, +0.94] | LOCO +0.88 to +0.94 | other matchings +0.89 to +0.91
- top9, unmatched: +0.80 [+0.58, +1.00] | within-set [+0.58, +0.88] | LOCO +0.60 to +0.82 | other matchings +0.80 to +0.80
- top9, matched: +0.90 [+0.80, +1.00] | within-set [+0.75, +0.95] | LOCO +0.70 to +0.95 | other matchings +0.82 to +0.92

**Head-to-head on leaky sets (v2 labels), AUROC points:**

- Forensics Adapter - Effort, unmatched: -5.8 [-20.2, +0.8] | within-set [-6.7, -5.0] | LOCO -6.8 to -4.2 | other matchings -5.8 to -5.8
- Forensics Adapter - Effort, matched: -5.6 [-21.7, +0.0] | within-set [-6.7, -4.6] | LOCO -6.4 to -3.9 | other matchings -6.0 to -5.3
- Forensics Adapter - Effort, shift: +0.2 [-1.0, +2.1] | within-set [-0.5, +1.0] | LOCO -0.2 to +0.3 | other matchings -0.1 to +0.5
- L14 A1 - L14 A2 recon, unmatched: -1.2 [-8.7, +2.4] | within-set [-1.7, -0.8] | LOCO -3.1 to -0.0 | other matchings -1.2 to -1.2
- L14 A1 - L14 A2 recon, matched: -1.1 [-7.5, +1.9] | within-set [-1.7, -0.5] | LOCO -2.8 to -0.1 | other matchings -1.1 to -0.9
- L14 A1 - L14 A2 recon, shift: +0.1 [-0.9, +1.8] | within-set [-0.3, +0.5] | LOCO -0.1 to +0.3 | other matchings +0.1 to +0.4
- SBI - DFB srm, unmatched: -2.8 [-9.1, +3.0] | within-set [-4.2, -1.5] | LOCO -4.3 to -2.1 | other matchings -2.8 to -2.8
- SBI - DFB srm, matched: -3.3 [-7.5, +3.0] | within-set [-5.0, -1.6] | LOCO -4.0 to -1.8 | other matchings -3.6 to -2.7
- SBI - DFB srm, shift: -0.4 [-2.3, +3.6] | within-set [-1.6, +0.7] | LOCO -0.8 to +2.5 | other matchings -0.7 to +0.1
- Forensics Adapter - L14 A1, unmatched: -6.0 [-7.8, -0.8] | within-set [-6.9, -5.3] | LOCO -6.6 to -2.1 | other matchings -6.0 to -6.0
- Forensics Adapter - L14 A1, matched: -5.6 [-7.5, -1.4] | within-set [-6.7, -4.6] | LOCO -6.0 to -2.6 | other matchings -6.2 to -5.7
- Forensics Adapter - L14 A1, shift: +0.4 [-1.1, +2.0] | within-set [-0.3, +1.2] | LOCO -0.5 to +0.6 | other matchings -0.1 to +0.3
- Effort - L14 A1, unmatched: -0.2 [-6.3, +13.6] | within-set [-1.1, +0.6] | LOCO -2.4 to +4.0 | other matchings -0.2 to -0.2
- Effort - L14 A1, matched: -0.0 [-5.5, +12.6] | within-set [-1.1, +1.0] | LOCO -2.1 to +3.7 | other matchings -0.6 to +0.0
- Effort - L14 A1, shift: +0.2 [-1.3, +2.1] | within-set [-0.5, +0.8] | LOCO -0.3 to +0.4 | other matchings -0.4 to +0.3

**Rank agreement clean vs leaky (m61 labels), Spearman:**

- all22, unmatched: +0.94 [+0.90, +0.98] | within-set [+0.91, +0.96] | LOCO +0.92 to +0.97 | other matchings +0.94 to +0.94
- all22, matched: +0.91 [+0.74, +0.96] | within-set [+0.90, +0.96] | LOCO +0.90 to +0.96 | other matchings +0.92 to +0.94
- all24, unmatched: +0.94 [+0.91, +0.98] | within-set [+0.90, +0.96] | LOCO +0.91 to +0.95 | other matchings +0.94 to +0.94
- all24, matched: +0.91 [+0.80, +0.97] | within-set [+0.89, +0.96] | LOCO +0.89 to +0.95 | other matchings +0.92 to +0.94
- top9, unmatched: +0.85 [+0.63, +1.00] | within-set [+0.70, +0.95] | LOCO +0.65 to +0.90 | other matchings +0.85 to +0.85
- top9, matched: +0.87 [+0.73, +0.98] | within-set [+0.73, +0.97] | LOCO +0.75 to +0.90 | other matchings +0.87 to +0.90

**Head-to-head on leaky sets (m61 labels), AUROC points:**

- Forensics Adapter - Effort, unmatched: -5.0 [-13.9, +3.0] | within-set [-5.8, -4.1] | LOCO -5.8 to -3.4 | other matchings -5.0 to -5.0
- Forensics Adapter - Effort, matched: -5.0 [-14.6, +2.2] | within-set [-6.1, -4.0] | LOCO -5.8 to -3.4 | other matchings -5.1 to -4.6
- Forensics Adapter - Effort, shift: -0.0 [-1.0, +1.5] | within-set [-0.8, +0.7] | LOCO -0.3 to +0.1 | other matchings -0.1 to +0.4
- L14 A1 - L14 A2 recon, unmatched: -1.0 [-8.2, +1.8] | within-set [-1.5, -0.5] | LOCO -2.3 to +0.1 | other matchings -1.0 to -1.0
- L14 A1 - L14 A2 recon, matched: -1.0 [-7.0, +1.4] | within-set [-1.5, -0.4] | LOCO -2.1 to -0.0 | other matchings -0.9 to -0.6
- L14 A1 - L14 A2 recon, shift: +0.0 [-0.7, +1.5] | within-set [-0.4, +0.4] | LOCO -0.2 to +0.2 | other matchings +0.1 to +0.4
- SBI - DFB srm, unmatched: -2.6 [-7.6, +4.9] | within-set [-3.9, -1.3] | LOCO -3.6 to -0.8 | other matchings -2.6 to -2.6
- SBI - DFB srm, matched: -3.0 [-7.6, +5.2] | within-set [-4.6, -1.5] | LOCO -4.2 to +1.4 | other matchings -3.4 to -2.6
- SBI - DFB srm, shift: -0.4 [-2.2, +3.1] | within-set [-1.5, +0.6] | LOCO -0.8 to +2.2 | other matchings -0.8 to +0.0
- Forensics Adapter - L14 A1, unmatched: -5.5 [-7.7, +0.6] | within-set [-6.4, -4.7] | LOCO -6.1 to -0.8 | other matchings -5.5 to -5.5
- Forensics Adapter - L14 A1, matched: -5.2 [-7.4, +0.3] | within-set [-6.3, -4.2] | LOCO -5.8 to -1.1 | other matchings -5.6 to -5.3
- Forensics Adapter - L14 A1, shift: +0.3 [-0.9, +1.6] | within-set [-0.4, +1.0] | LOCO -0.3 to +0.5 | other matchings -0.1 to +0.2
- Effort - L14 A1, unmatched: -0.5 [-5.0, +11.8] | within-set [-1.4, +0.4] | LOCO -2.6 to +2.8 | other matchings -0.5 to -0.5
- Effort - L14 A1, matched: -0.2 [-4.4, +10.8] | within-set [-1.2, +0.9] | LOCO -2.1 to +2.8 | other matchings -0.8 to -0.3
- Effort - L14 A1, shift: +0.3 [-1.0, +1.5] | within-set [-0.4, +1.0] | LOCO +0.0 to +0.5 | other matchings -0.3 to +0.2

Per-set changes (frame): 136 of 462 set x detector cells have a within-set interval excluding 0; largest |change| 15.8 (DFB meso4, df40_fomm).
Per-set changes (video): 125 of 462 set x detector cells have a within-set interval excluding 0; largest |change| 13.1 (DFB meso4, df40_fomm).
Top-9 pools (fixed from clean-set unmatched frame AUROC): v1 ['L14 A1', 'Forensics Adapter', 'L14 A2 recon', 'Effort', 'B16 A1 (90ep)', 'B16 A1 (12ep)', 'B16 A2 (12ep)', 'B16 A2f (12ep)', 'SBI']; v2 ['L14 A1', 'Forensics Adapter', 'Effort', 'L14 A2 recon', 'B16 A1 (90ep)', 'B16 A1 (12ep)', 'B16 A2f (12ep)', 'B16 A2 (12ep)', 'SBI']; m61 ['L14 A1', 'Forensics Adapter', 'Effort', 'L14 A2 recon', 'B16 A1 (90ep)', 'B16 A1 (12ep)', 'B16 A2 (12ep)', 'B16 A2f (12ep)', 'DFB ucf'].
