# Counterfactual re-analysis (Table 2), full matrix

Detectors with every cell: 21 (B16 A1 (12ep), B16 A2 (12ep), B16 A2f (12ep) missing).

- 128 px: 24 of 24 methods changed; unchanged (pixel-identical sample): none
- pair-min: 7 of 24 methods changed; unchanged (pixel-identical sample): DiT, StyleGANXL, deepfacelab, sadtalker, simswap, whichfaceisreal, SiT, StyleGAN3, blendface, facedancer, fsgan, inswap, uniface, fomm, lia, tpsm, wav2lip
- pair-min + JPEG 75: 24 of 24 methods changed; unchanged (pixel-identical sample): none

| variant | sets | Kendall tau (all 24 sets) | mean abs change (all) | sets changed | Kendall tau (changed only) | mean abs change (changed only) |
|---|---|---|---|---|---|---|
| 128 px | 24 | 0.86 | 2.3 | 24 | 0.86 | 2.3 |
| pair-min | 24 | 0.97 | 0.5 | 7 | 0.93 | 1.7 |
| pair-min + JPEG 75 | 24 | 0.88 | 4.0 | 24 | 0.88 | 4.0 |

## 15 largest single-cell changes (AUROC points), all variants, all detectors

| variant | method | detector | original | matched | change |
|---|---|---|---|---|---|
| pair-min + JPEG 75 | MidJourney | UnivFD linear | 0.728 | 0.381 | -34.7 |
| pair-min + JPEG 75 | StyleGAN3 | SBI | 0.768 | 0.426 | -34.3 |
| pair-min + JPEG 75 | styleclip | SBI | 0.768 | 0.516 | -25.3 |
| pair-min + JPEG 75 | CollabDiff | L14 A2 recon | 0.959 | 0.731 | -22.8 |
| pair-min + JPEG 75 | CollabDiff | UnivFD linear | 0.793 | 0.565 | -22.8 |
| pair-min + JPEG 75 | styleclip | DFB srm | 0.764 | 0.542 | -22.2 |
| pair-min + JPEG 75 | MidJourney | Effort | 0.537 | 0.315 | -22.2 |
| pair-min + JPEG 75 | StyleGAN3 | DFB recce | 0.814 | 0.606 | -20.8 |
| pair-min + JPEG 75 | StyleGAN3 | DFB core | 0.891 | 0.686 | -20.6 |
| pair-min + JPEG 75 | lia | B16 A1 (90ep) | 0.891 | 0.698 | -19.3 |
| pair-min + JPEG 75 | CollabDiff | SBI | 0.698 | 0.505 | -19.3 |
| 128 px | heygen | UnivFD linear | 0.814 | 0.623 | -19.1 |
| pair-min + JPEG 75 | styleclip | Xception (DFB-ckpt) | 0.802 | 0.619 | -18.4 |
| pair-min + JPEG 75 | styleclip | DFB f3net | 0.559 | 0.375 | -18.3 |
| pair-min + JPEG 75 | StyleGAN3 | DFB ucf | 0.797 | 0.618 | -17.8 |

## Largest change per variant

- 128 px: UnivFD linear on heygen, -19.1
- pair-min: L14 A2 recon on CollabDiff, -8.1
- pair-min + JPEG 75: UnivFD linear on MidJourney, -34.7
