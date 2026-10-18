# Audit: detector ranking on source-clean vs source-leaky sets

Video AUROC; zero-shot, trained on FF++ c23 only. Source-only AUROC = what a gradient-boosted classifier on pixel statistics reaches without looking at the face (E1).

| set | source-only | GenD-recipe L/14 (ours, A1, 3 seeds) | + recon negatives L/14 (ours, A2, 3 seeds) | GenD-recipe B/16 (ours, A1) | Effort | Forensics Adapter | SBI | Xception | UnivFD linear | UnivFD kNN |
|---|---|---|---|---|---|---|---|---|---|---|
| celebdf | 0.45 | 0.940 | 0.942 | 0.879 | 0.922 | 0.936 | 0.850 | 0.808 | 0.771 | 0.629 |
| dfdcp | 0.44 | 0.873 | 0.862 | 0.824 | 0.860 | 0.922 | 0.855 | 0.735 | 0.729 | 0.559 |
| dfdc | 0.64 | 0.882 | 0.880 | 0.811 | 0.826 | 0.858 | 0.773 | 0.677 | 0.688 | 0.605 |
| dfd | 0.53 | 0.941 | 0.936 | 0.924 | 0.929 | 0.932 | 0.830 | 0.871 | 0.811 | 0.725 |
| wild | 0.86 | 0.934 | 0.914 | 0.889 | 0.909 | 0.884 | 0.786 | 0.816 | 0.811 | 0.657 |
| df40_CollabDiff | 0.99 | 0.759 | 0.959 | 0.696 | 0.817 | 0.755 | 0.698 | 0.778 | 0.793 | 0.553 |
| df40_DiT | 0.87 | 0.632 | 0.681 | 0.545 | 0.754 | 0.626 | 0.461 | 0.511 | 0.589 | 0.563 |
| df40_MidJourney | 0.98 | 0.622 | 0.672 | 0.512 | 0.537 | 0.447 | 0.511 | 0.615 | 0.728 | 0.360 |
| df40_StyleGANXL | 0.95 | 0.963 | 0.971 | 0.844 | 0.981 | 0.880 | 0.366 | 0.782 | 0.972 | 0.810 |
| df40_deepfacelab | 0.57 | 0.983 | 0.965 | 0.871 | 0.952 | 0.943 | 0.819 | 0.722 | 0.762 | 0.721 |
| df40_heygen | 0.92 | 0.812 | 0.787 | 0.789 | 0.825 | 0.736 | 0.676 | 0.837 | 0.814 | 0.786 |
| df40_pixart | 0.99 | 0.987 | 0.997 | 0.981 | 0.988 | 0.854 | 0.933 | 0.769 | 0.985 | 0.838 |
| df40_sadtalker | 0.82 | 0.546 | 0.471 | 0.480 | 0.517 | 0.525 | 0.396 | 0.484 | 0.493 | 0.507 |
| df40_sd2.1 | 0.98 | 0.986 | 0.992 | 0.980 | 0.975 | 0.860 | 0.922 | 0.840 | 0.937 | 0.722 |
| df40_simswap | 0.84 | 0.820 | 0.832 | 0.738 | 0.819 | 0.718 | 0.770 | 0.466 | 0.696 | 0.636 |
| df40_styleclip | 0.99 | 0.872 | 0.961 | 0.808 | 0.918 | 0.759 | 0.768 | 0.802 | 0.907 | 0.736 |
| df40_whichfaceisreal | 0.83 | 0.448 | 0.629 | 0.453 | 0.754 | 0.469 | 0.363 | 0.470 | 0.648 | 0.543 |

## Rank agreement between source-clean and source-leaky sets (Spearman over the 9 detectors' mean AUROC)

| clean/leaky cut (source-only AUROC) | n clean | n leaky | Spearman | 95% set-bootstrap CI |
|---|---|---|---|---|
| 0.6 | 4 | 13 | 0.60 | [0.35, 0.82] |
| 0.7 | 5 | 12 | 0.55 | [0.28, 0.77] |
| 0.85 | 8 | 9 | 0.83 | [0.35, 0.92] |
| 0.9 | 10 | 7 | 0.70 | [0.35, 0.87] |

## Mean AUROC and rank at the 0.7 cut

| detector | clean mean (rank) | leaky mean (rank) | rank change |
|---|---|---|---|
| GenD-recipe L/14 (ours, A1, 3 seeds) | 0.924 (1) | 0.782 (3) | -2 |
| + recon negatives L/14 (ours, A2, 3 seeds) | 0.917 (3) | 0.822 (1) | +2 |
| GenD-recipe B/16 (ours, A1) | 0.862 (5) | 0.726 (5) | +0 |
| Effort | 0.898 (4) | 0.816 (2) | +2 |
| Forensics Adapter | 0.918 (2) | 0.709 (6) | -4 |
| SBI | 0.826 (6) | 0.638 (9) | -3 |
| Xception | 0.763 (7) | 0.681 (7) | +0 |
| UnivFD linear | 0.752 (8) | 0.781 (4) | +4 |
| UnivFD kNN | 0.648 (9) | 0.643 (8) | +1 |
