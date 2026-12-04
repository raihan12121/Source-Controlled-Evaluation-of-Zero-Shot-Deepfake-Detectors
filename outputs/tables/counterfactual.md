# Counterfactual: original vs matched DF40 test sets

Detectors: 9; sets: 12 DF40 methods; video AUROC (image-level sets: frame = video). Missing cells: 0.

## 1. Mean AUROC over the 12 sets and rank per variant

| detector | original | matched 128 px | matched pair-min | pair-min + JPEG75 |
|---|---|---|---|---|
| L14 A1 (3 seeds) | 0.786 (3) | 0.783 (3) | 0.787 (3) | 0.763 (3) |
| L14 A2 recon (3 seeds) | 0.827 (1) | 0.804 (1) | 0.821 (1) | 0.795 (1) |
| B16 A1 | 0.725 (5) | 0.715 (5) | 0.721 (5) | 0.707 (4) |
| Effort | 0.820 (2) | 0.795 (2) | 0.819 (2) | 0.774 (2) |
| Forensics Adapter | 0.714 (6) | 0.712 (6) | 0.714 (6) | 0.682 (6) |
| SBI | 0.640 (9) | 0.606 (8) | 0.629 (9) | 0.568 (9) |
| Xception | 0.673 (7) | 0.669 (7) | 0.668 (7) | 0.644 (7) |
| UnivFD linear | 0.777 (4) | 0.760 (4) | 0.783 (4) | 0.690 (5) |
| UnivFD kNN | 0.648 (8) | 0.605 (9) | 0.637 (8) | 0.594 (8) |

Kendall tau between the detector ranking on the original sets and on each matched variant (bootstrap over the 12 sets, 2000 draws):

| variant | tau | 95% CI |
|---|---|---|
| matched 128 px | 0.94 | [0.78, 1.00] |
| matched pair-min | 1.00 | [0.89, 1.00] |
| pair-min + JPEG75 | 0.94 | [0.61, 1.00] |

## 2. AUROC change, matched pair-min + JPEG75 minus original (points)

| set | L14 A1 (3 seeds) | L14 A2 recon (3 seeds) | B16 A1 | Effort | Forensics Adapter | SBI | Xception | UnivFD linear | UnivFD kNN |
|---|---|---|---|---|---|---|---|---|---|
| CollabDiff | -14.6 | -22.8 | -8.5 | -16.0 | -12.0 | -19.3 | -11.4 | -22.8 | -8.2 |
| DiT | +6.9 | +3.4 | +5.0 | -1.2 | +2.5 | +6.6 | +2.9 | -2.9 | -1.3 |
| MidJourney | -1.2 | +4.5 | +9.2 | -22.2 | -7.0 | -6.6 | +0.4 | -34.7 | -5.5 |
| StyleGANXL | -2.6 | -3.0 | -11.3 | -1.9 | -2.6 | -16.3 | -6.7 | -5.9 | -9.0 |
| deepfacelab | +0.0 | -0.1 | -2.8 | -1.1 | -1.4 | -2.3 | +3.0 | +3.3 | -5.0 |
| heygen | +5.0 | +7.0 | +5.1 | +8.4 | +10.8 | -5.7 | -0.7 | +2.0 | -11.2 |
| pixart | -3.4 | -0.9 | -2.4 | -1.1 | -6.6 | -7.8 | -1.1 | -5.1 | -4.5 |
| sadtalker | -2.3 | -4.1 | +2.2 | +2.4 | +2.8 | +2.1 | +3.4 | -1.4 | +1.5 |
| sd2.1 | -1.4 | -2.0 | -4.1 | -2.6 | -13.9 | -7.1 | -3.5 | -12.8 | -6.9 |
| simswap | -4.9 | -1.5 | -6.2 | -0.9 | +2.4 | -5.2 | -0.7 | -1.2 | -2.0 |
| styleclip | -11.5 | -11.2 | -6.8 | -12.2 | -14.7 | -25.3 | -18.4 | -15.5 | -11.1 |
| whichfaceisreal | +2.5 | -7.1 | -0.7 | -6.7 | +0.7 | -0.4 | -2.0 | -7.6 | -1.1 |
| mean abs change | 4.7 | 5.6 | 5.4 | 6.4 | 6.5 | 8.7 | 4.5 | 9.6 | 5.6 |

## 3. Reconstruction-negative gain, A2 minus A1 (ViT-L/14, mean of 3 seeds; in brackets: number of seeds with the same sign)

| set | original | matched 128 px | matched pair-min | pair-min + JPEG75 |
|---|---|---|---|---|
| CollabDiff | +20.0 (3/3) | +6.8 (3/3) | +12.4 (3/3) | +11.8 (3/3) |
| DiT | +4.9 (3/3) | +2.7 (3/3) | +4.9 (3/3) | +1.4 (2/3) |
| MidJourney | +5.0 (2/3) | +9.7 (3/3) | +7.3 (2/3) | +10.7 (3/3) |
| StyleGANXL | +0.8 (3/3) | +2.0 (3/3) | +0.8 (3/3) | +0.4 (2/3) |
| deepfacelab | -1.8 (3/3) | -2.8 (3/3) | -1.8 (3/3) | -1.9 (3/3) |
| heygen | -2.5 (3/3) | +1.0 (2/3) | -2.4 (3/3) | -0.5 (1/3) |
| pixart | +1.0 (3/3) | +1.2 (3/3) | +1.0 (3/3) | +3.4 (3/3) |
| sadtalker | -7.4 (3/3) | -5.5 (3/3) | -7.4 (3/3) | -9.3 (3/3) |
| sd2.1 | +0.6 (3/3) | +0.8 (3/3) | +0.6 (3/3) | -0.0 (2/3) |
| simswap | +1.3 (2/3) | -2.0 (3/3) | +1.3 (2/3) | +4.6 (3/3) |
| styleclip | +8.9 (3/3) | +3.7 (3/3) | +5.0 (3/3) | +9.2 (3/3) |
| whichfaceisreal | +18.1 (3/3) | +8.4 (3/3) | +18.1 (3/3) | +8.5 (3/3) |

## 4. Source-only leak (all low-level features; frequency group in brackets) per variant

| set | original | matched 128 px | matched pair-min | pair-min + JPEG75 |
|---|---|---|---|---|
| CollabDiff | 1.00 (1.00) | 0.97 (0.91) | 0.98 (0.91) | 0.94 (0.88) |
| DiT | 0.85 (0.71) | 0.76 (0.64) | 0.85 (0.71) | 0.68 (0.65) |
| MidJourney | 0.99 (0.81) | 0.98 (0.86) | 0.99 (0.96) | 0.98 (0.92) |
| StyleGANXL | 0.95 (0.85) | 0.90 (0.81) | 0.95 (0.85) | 0.90 (0.81) |
| deepfacelab | 0.69 (0.67) | 0.67 (0.67) | 0.69 (0.67) | 0.69 (0.67) |
| heygen | 0.90 (0.92) | 0.79 (0.64) | 0.81 (0.77) | 0.79 (0.77) |
| pixart | 0.98 (0.87) | 0.98 (0.87) | 0.99 (0.88) | 0.98 (0.89) |
| sadtalker | 0.82 (0.79) | 0.83 (0.79) | 0.82 (0.79) | 0.82 (0.79) |
| sd2.1 | 0.99 (0.93) | 0.98 (0.84) | 0.99 (0.91) | 0.98 (0.86) |
| simswap | 0.84 (0.62) | 0.82 (0.60) | 0.84 (0.62) | 0.81 (0.62) |
| styleclip | 1.00 (1.00) | 0.97 (0.94) | 0.98 (0.94) | 0.95 (0.93) |
| whichfaceisreal | 0.86 (0.79) | 0.85 (0.77) | 0.86 (0.79) | 0.85 (0.78) |
