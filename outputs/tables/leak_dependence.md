# Leak dependence of detector AUROC

17 original sets; leak = source-only AUROC (all low-level features), range 0.48-1.00.

## 1. Per-detector slope of AUROC on leak (AUROC points per +0.1 leak), bootstrap over sets

| detector | slope | 95% CI |
|---|---|---|
| L14 A1 | -1.90 | [-5.03, +1.71] |
| L14 A2 recon | -0.42 | [-3.60, +3.89] |
| B16 A1 | -1.92 | [-5.42, +2.55] |
| Effort | -0.96 | [-3.85, +2.41] |
| Forensics Adapter | -4.18 | [-7.29, -1.11] |
| SBI | -3.32 | [-7.15, +1.09] |
| Xception | -0.61 | [-3.46, +4.02] |
| UnivFD linear | +2.37 | [-0.14, +6.44] |
| UnivFD kNN | +0.62 | [-2.66, +3.53] |

## 2. Two-way fixed effects: extra AUROC points per +0.1 leak relative to L14 A1 (set effects absorbed)

| detector | interaction | 95% CI | CI excludes 0 |
|---|---|---|---|
| L14 A2 recon | +1.48 | [+0.42, +3.22] | yes |
| B16 A1 | -0.02 | [-0.87, +1.07] | no |
| Effort | +0.94 | [-0.33, +2.27] | no |
| Forensics Adapter | -2.28 | [-3.47, -1.13] | yes |
| SBI | -1.42 | [-4.88, +1.01] | no |
| Xception | +1.29 | [-0.53, +4.25] | no |
| UnivFD linear | +4.27 | [+3.11, +6.52] | yes |
| UnivFD kNN | +2.52 | [+0.04, +4.62] | yes |

## 3. Within-family rank agreement (cleaner half vs leakier half of each family)

| family | sets (leak) | Spearman |
|---|---|---|
| swap | celebdf 0.48, dfdcp 0.50, dfd 0.55, dfdc 0.64, deepfacelab 0.69, simswap 0.84 | 0.85 |
| synth | DiT 0.85, whichfaceisreal 0.86, StyleGANXL 0.95, pixart 0.98, MidJourney 0.99, sd2.1 0.99 | 0.63 |
