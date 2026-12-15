# Phase 4 / E6: reconstruction negatives from two autoencoder families, crossed (scripts/99_recon_crossed.py)

ViT-B/16, 12 epochs (the paper's pilot scale), 3 seeds per variant. Test sets: FFHQ aligned reals vs their reconstruction by each autoencoder at 224 (sdxl = the paper's aligned_224). AUROC (single image = video). Mean over seeds [min, max]; per-seed in the CSV.

| training negatives | recon_sd15 | recon_sdxl | recon_vq | synthesis | editing | face-swap clean 4 |
|---|---|---|---|---|---|---|
| A1 (no recon) | 0.595 [0.591, 0.597] | 0.620 [0.613, 0.628] | 0.710 [0.690, 0.728] | 0.709 [0.701, 0.717] | 0.774 [0.738, 0.808] | 0.851 [0.847, 0.854] |
| A2 sd15 negatives | 0.665 [0.630, 0.695] | 0.563 [0.489, 0.600] | 0.777 [0.757, 0.793] | 0.735 [0.723, 0.744] | 0.891 [0.862, 0.911] | 0.836 [0.833, 0.839] |
| A2 vq negatives | 0.546 [0.522, 0.558] | 0.600 [0.585, 0.610] | 0.903 [0.897, 0.914] | 0.747 [0.744, 0.754] | 0.832 [0.827, 0.837] | 0.841 [0.836, 0.848] |

Differences to A1, mean over seeds (AUROC points; seeds are not paired, so the spread of the A1 seeds is the noise floor):

| training negatives | recon_sd15 | recon_sdxl | recon_vq | synthesis | editing | face-swap clean 4 |
|---|---|---|---|---|---|---|
| A2 sd15 negatives | +7.0 | -5.7 | +6.6 | +2.6 | +11.7 | -1.5 |
| A2 vq negatives | -4.9 | -2.0 | +19.3 | +3.8 | +5.8 | -1.0 |
