# Cluster bootstrap over 11 independent real-image sources (3000 draws)

Clusters: celeba_like (2 sets); celebdf_pool (19 sets); deepspeak (1 sets); df40_MidJourney (1 sets); df40_deepfacelab (1 sets); df40_heygen (1 sets); df40_whichfaceisreal (1 sets); dfd (1 sets); dfdc (1 sets); dfdcp (1 sets); wild (1 sets)

## 1. Rank agreement between clean and leaky sets (Spearman)

| detectors | estimate | set-level CI (old) | cluster CI (new) |
|---|---|---|---|
| all 24 | 0.83 | [0.74, 0.89] | [0.40, 0.87] |
| 9 strongest | 0.27 | [0.03, 0.63] | [-0.18, 0.57] |

## 2. Leak dependence: extra AUROC points per +0.1 leak relative to L14 A1

| detector | estimate | set-level CI (old) | cluster CI (new) | cluster CI excludes 0 |
|---|---|---|---|---|
| L14 A2 recon | +1.42 | [+0.49, +2.96] | [+0.59, +3.50] | yes |
| B16 A2 (12ep) | +0.91 | - | [+0.04, +3.47] | yes |
| B16 A2f (12ep) | +1.05 | - | [+0.07, +3.08] | yes |
| Forensics Adapter | -2.75 | [-4.24, -1.41] | [-3.42, -1.01] | yes |
| UnivFD linear | +3.48 | [+2.29, +5.41] | [+2.46, +7.01] | yes |
| UnivFD kNN | +2.21 | [+0.59, +3.72] | [+1.03, +4.78] | yes |
| DFB meso4 | +2.18 | - | [+0.83, +6.25] | yes |

7 of 23 detectors have a cluster interval that excludes 0.

## 3. Head-to-head: pairs of strong detectors (clean minus leaky difference)

12 of 36 pairs flip sign; 17 of 36 have a cluster interval excluding 0; 9 both (set-level: 12, 21, 10).

| A | B | clean | leaky | clean minus leaky [cluster 95% CI] | flip | sig |
|---|---|---|---|---|---|---|
| Forensics Adapter | UnivFD linear | +15.6 | -3.6 | +19.2 [+15.4, +31.5] | FLIP | sig |
| UnivFD linear | SBI | -6.3 | +12.6 | -18.8 [-26.2, -14.4] | FLIP | sig |
| UnivFD linear | B16 A1 (90ep) | -11.0 | +1.4 | -12.4 [-23.8, -9.5] | FLIP | sig |
| L14 A1 | UnivFD linear | +16.4 | +4.3 | +12.1 [+8.5, +25.7] |  | sig |
| Forensics Adapter | DFB srm | +15.1 | +4.3 | +10.7 [+5.0, +26.9] |  | sig |
| SBI | DFB srm | +5.7 | -4.7 | +10.4 [+4.8, +21.3] | FLIP | sig |
| Effort | Forensics Adapter | -1.6 | +8.4 | -10.1 [-16.8, -5.7] | FLIP | sig |
| Forensics Adapter | DFB ucf | +14.9 | +4.8 | +10.1 [+4.7, +23.6] |  | sig |
| L14 A2 recon | Forensics Adapter | +0.1 | +10.0 | -9.9 [-18.5, -6.2] |  | sig |
| SBI | DFB ucf | +5.5 | -4.2 | +9.7 [+3.6, +18.7] | FLIP | sig |
| L14 A2 recon | SBI | +9.5 | +19.0 | -9.5 [-14.0, -2.9] |  | sig |
| L14 A2 recon | UnivFD linear | +15.7 | +6.4 | +9.3 [+6.5, +17.5] |  | sig |
| UnivFD linear | DFB ucf | -0.7 | +8.4 | -9.1 [-14.5, -1.2] | FLIP | sig |
| Effort | UnivFD linear | +14.0 | +4.9 | +9.1 [+6.5, +18.4] |  | sig |
| UnivFD linear | DFB srm | -0.5 | +7.9 | -8.5 [-11.8, +0.5] | FLIP |  |
| L14 A1 | Forensics Adapter | +0.8 | +7.8 | -7.1 [-9.9, -1.1] |  | sig |
| Forensics Adapter | B16 A1 (90ep) | +4.6 | -2.2 | +6.8 [+3.8, +9.8] | FLIP | sig |
| L14 A1 | Effort | +2.4 | -0.6 | +3.0 [-1.2, +13.8] | FLIP |  |
| L14 A1 | L14 A2 recon | +0.7 | -2.2 | +2.8 [+0.6, +12.2] | FLIP | sig |
| DFB srm | DFB ucf | -0.2 | +0.5 | -0.7 [-8.9, +2.3] | FLIP |  |

## 4. Reconstruction negatives (ViT-L/14 A2 minus A1), mean over sets per family

| family | sets | mean | cluster 95% CI |
|---|---|---|---|
| editing | 3 | +10.3 | [+2.1, +14.5] |
| synthesis | 8 | +4.5 | [+2.2, +18.1] |
| face-swap | 11 | -0.7 | [-1.4, -0.5] |
| reenact | 6 | -1.3 | [-2.5, -1.1] |
| wild | 2 | -1.9 | [-2.0, -1.7] |
