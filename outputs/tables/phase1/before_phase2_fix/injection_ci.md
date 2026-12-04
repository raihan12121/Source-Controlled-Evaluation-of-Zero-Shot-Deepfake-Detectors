# Injection test (Section 5.6) with source-grouped intervals (B = 2000)

Video AUROC; point estimates identical to outputs/tables/injection.md (checked to 1e-6). Interval: within-set bootstrap of identities / source videos, the same draw for every variant and detector; the four sets are held fixed. Response = (fake_x - real_x) / 2 in AUROC points, mean over the four sets; positive = lower quality read as 'fake'. p: two-sided bootstrap; Holm and BH over the 48 responses.

| detector | base | response to downsizing [95% CI] | Holm p | response to JPEG [95% CI] | Holm p |
|---|---|---|---|---|---|
| L14 A1 | 0.908 | -2.2 [-2.7, -1.7] | 0.024 | +2.8 [+2.1, +3.6] | 0.024 |
| L14 A2 recon | 0.908 | -2.1 [-2.7, -1.5] | 0.024 | +5.8 [+5.0, +6.7] | 0.024 |
| B16 A1 (90ep) | 0.859 | -1.5 [-1.9, -1.1] | 0.024 | +3.2 [+2.0, +4.3] | 0.024 |
| B16 A1 (12ep) | 0.846 | -0.3 [-0.7, +0.2] | 1 | +7.8 [+6.6, +9.1] | 0.024 |
| B16 A2 (12ep) | 0.829 | +1.6 [+1.0, +2.1] | 0.024 | +8.5 [+7.2, +9.9] | 0.024 |
| B16 A2f (12ep) | 0.825 | +1.7 [+1.2, +2.3] | 0.024 | +8.4 [+7.0, +9.8] | 0.024 |
| Effort | 0.888 | +0.8 [+0.4, +1.3] | 0.024 | -4.1 [-5.0, -3.2] | 0.024 |
| Forensics Adapter | 0.915 | -1.3 [-1.6, -1.0] | 0.024 | -5.1 [-5.8, -4.3] | 0.024 |
| SBI | 0.824 | +0.2 [-0.3, +0.6] | 1 | -5.7 [-6.7, -4.7] | 0.024 |
| Xception (DFB-ckpt) | 0.770 | -3.5 [-3.9, -3.1] | 0.024 | -19.2 [-20.6, -17.9] | 0.024 |
| UnivFD linear | 0.747 | +13.0 [+12.0, +14.0] | 0.024 | -30.6 [-32.0, -29.1] | 0.024 |
| UnivFD kNN | 0.624 | -1.5 [-2.5, -0.5] | 0.024 | -3.6 [-5.1, -2.0] | 0.024 |
| DFB ucf | 0.747 | -3.1 [-3.5, -2.8] | 0.024 | -13.6 [-14.9, -12.4] | 0.024 |
| DFB srm | 0.747 | -4.8 [-5.3, -4.3] | 0.024 | -17.8 [-19.1, -16.6] | 0.024 |
| DFB spsl | 0.743 | -4.6 [-5.1, -4.1] | 0.024 | -0.0 [-1.0, +1.0] | 1 |
| DFB f3net | 0.742 | -3.0 [-3.4, -2.7] | 0.024 | -17.1 [-18.3, -15.9] | 0.024 |
| DFB core | 0.764 | -0.1 [-0.5, +0.3] | 1 | -13.4 [-14.6, -12.1] | 0.024 |
| DFB recce | 0.750 | -0.8 [-1.2, -0.4] | 0.024 | -24.4 [-25.9, -22.9] | 0.024 |
| DFB effnb4 | 0.725 | -1.0 [-1.4, -0.6] | 0.024 | -11.2 [-12.2, -10.2] | 0.024 |
| DFB capsule | 0.684 | +3.8 [+3.4, +4.2] | 0.024 | -17.2 [-18.2, -16.3] | 0.024 |
| DFB ffd | 0.744 | -6.6 [-7.1, -6.1] | 0.024 | -14.5 [-15.8, -13.3] | 0.024 |
| DFB cnnaug | 0.575 | +0.9 [+0.7, +1.2] | 0.024 | -4.1 [-4.5, -3.7] | 0.024 |
| DFB meso4 | 0.486 | +0.6 [+0.4, +0.8] | 0.024 | -0.8 [-1.0, -0.6] | 0.024 |
| DFB meso4incep | 0.678 | +3.5 [+3.1, +4.0] | 0.024 | -8.6 [-9.4, -7.9] | 0.024 |

Responses with Holm p < 0.05: JPEG 23 of 24 (6 read compression as 'fake', 17 as 'real'); downsizing 21 of 24.
JPEG, 'real' direction (Holm < 0.05): Effort, Forensics Adapter, SBI, Xception (DFB-ckpt), UnivFD linear, UnivFD kNN, DFB ucf, DFB srm, DFB f3net, DFB core, DFB recce, DFB effnb4, DFB capsule, DFB ffd, DFB cnnaug, DFB meso4, DFB meso4incep
JPEG, 'fake' direction (Holm < 0.05): L14 A1, L14 A2 recon, B16 A1 (90ep), B16 A1 (12ep), B16 A2 (12ep), B16 A2f (12ep)
Downsizing (Holm < 0.05): L14 A1 (-2.2), L14 A2 recon (-2.1), B16 A1 (90ep) (-1.5), B16 A2 (12ep) (+1.6), B16 A2f (12ep) (+1.7), Effort (+0.8), Forensics Adapter (-1.3), Xception (DFB-ckpt) (-3.5), UnivFD linear (+13.0), UnivFD kNN (-1.5), DFB ucf (-3.1), DFB srm (-4.8), DFB spsl (-4.6), DFB f3net (-3.0), DFB recce (-0.8), DFB effnb4 (-1.0), DFB capsule (+3.8), DFB ffd (-6.6), DFB cnnaug (+0.9), DFB meso4 (+0.6), DFB meso4incep (+3.5)

Detectors with base AUROC >= 0.74: 18. Mean |response|: JPEG 11.2 [10.7, 11.8], downsizing 2.8 [2.7, 3.0] (|.| of a bootstrap mean is biased upwards near 0; read as a description).

Per set: number of the four sets whose own interval excludes 0 (the per-set table is injection_ci_perset.csv).

| detector | downsizing: sets with CI excl. 0 | JPEG: sets with CI excl. 0 |
|---|---|---|
| L14 A1 | 3 / 4 | 4 / 4 |
| L14 A2 recon | 1 / 4 | 3 / 4 |
| B16 A1 (90ep) | 3 / 4 | 3 / 4 |
| B16 A1 (12ep) | 3 / 4 | 3 / 4 |
| B16 A2 (12ep) | 4 / 4 | 4 / 4 |
| B16 A2f (12ep) | 4 / 4 | 3 / 4 |
| Effort | 2 / 4 | 3 / 4 |
| Forensics Adapter | 3 / 4 | 4 / 4 |
| SBI | 2 / 4 | 3 / 4 |
| Xception (DFB-ckpt) | 4 / 4 | 4 / 4 |
| UnivFD linear | 4 / 4 | 4 / 4 |
| UnivFD kNN | 1 / 4 | 4 / 4 |
| DFB ucf | 4 / 4 | 4 / 4 |
| DFB srm | 4 / 4 | 4 / 4 |
| DFB spsl | 4 / 4 | 3 / 4 |
| DFB f3net | 4 / 4 | 4 / 4 |
| DFB core | 2 / 4 | 4 / 4 |
| DFB recce | 3 / 4 | 4 / 4 |
| DFB effnb4 | 3 / 4 | 4 / 4 |
| DFB capsule | 4 / 4 | 4 / 4 |
| DFB ffd | 4 / 4 | 4 / 4 |
| DFB cnnaug | 3 / 4 | 4 / 4 |
| DFB meso4 | 4 / 4 | 4 / 4 |
| DFB meso4incep | 3 / 4 | 4 / 4 |
