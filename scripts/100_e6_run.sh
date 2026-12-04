#!/usr/bin/env bash
# Phase 4 / E6: train A2 with VQ-f4 reconstruction negatives (3 seeds, the 12-epoch ViT-B/16 pilot config of outputs/E3_pilot/A2)
# and evaluate A1, A2 (SD-1.5 negatives) and A2vq on the crossed reconstruction sets and the test sets used in the comparison.
# Skips finished runs.   bash scripts/100_e6_run.sh
set -e
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore SANECLIP_MAX_WORKERS=2
SETS="aligned_224 aligned_224_sd15 aligned_224_vq celebdf dfdc dfd dfdcp df40_DiT df40_MidJourney df40_StyleGANXL df40_pixart df40_sd2.1 df40_whichfaceisreal df40_SiT df40_StyleGAN3 df40_CollabDiff df40_styleclip df40_e4e"
for S in 0 1 2; do
  OUT=outputs/E6/A2vq/seed$S
  [ -f $OUT/best.pt ] || py -3.11 scripts/train.py --config outputs/E3_pilot/A2/seed$S/config_resolved.yaml --out $OUT \
      --set data.manifest=data/manifests/train_val_vq.csv train.seed=$S
done
for D in outputs/E3_pilot/A1/seed0 outputs/E3_pilot/A1/seed1 outputs/E3_pilot/A1/seed2 outputs/E3_pilot/A2/seed0 outputs/E3_pilot/A2/seed1 \
         outputs/E3_pilot/A2/seed2 outputs/E6/A2vq/seed0 outputs/E6/A2vq/seed1 outputs/E6/A2vq/seed2; do
  TODO=""
  for s in $SETS; do [ -f $D/eval/$s.json ] || TODO="$TODO $s"; done
  [ -z "$TODO" ] || py -3.11 scripts/08_evaluate_all.py --ckpt $D/best.pt --sets $TODO
done
py -3.11 scripts/99_recon_crossed.py --step compare
echo E6 DONE
