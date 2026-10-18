#!/bin/bash
# one 95-minute chunk of the ViT-L/14 90-epoch A2 (reconstruction negatives); re-run until train_log.json exists, then it evaluates
cd "/d/Final Model train for paper/SANE-CLIP"
PY="/c/Users/Muhammad Raihan/AppData/Local/Programs/Python/Python311/python.exe"
D=outputs/E0/L14_recon_90ep_seed0
echo "=== chunk $(date +%T)"
"$PY" scripts/train.py --config configs/base.yaml --out $D --set model.name=ViT-L-14 train.seed=0 train.epochs=90 train.steps_per_epoch=200 train.val_every=5 train.max_minutes=95 train.workers=4 train.val_videos=200 data.paired_frac=0.5 data.recon_frac=0.2 model.use_eraser=false erasure.enabled=false >> outputs/E0/L14_recon_90ep.log 2>&1
echo "train exit $?"; tail -2 outputs/E0/L14_recon_90ep.log | cut -c1-200
if [ -f $D/train_log.json ]; then
  "$PY" scripts/08_evaluate_all.py --ckpt $D/best.pt --sets ffpp_test ffpp_faceshifter celebdf dfdcp dfdc wild aligned_224 aligned_512 >> outputs/E0/L14_recon_90ep.log 2>&1; echo "eval exit $?"
fi
echo "=== end $(date +%T)"
