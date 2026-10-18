#!/bin/bash
# ViT-L/14, 90 epochs, one variant+seed, run to completion in 95-minute chunks, then evaluate the 8 key sets + DFD/DF40.
#   bash scripts/l14_seed.sh A1|A2 <seed>
cd "/d/Final Model train for paper/SANE-CLIP"
PY="/c/Users/Muhammad Raihan/AppData/Local/Programs/Python/Python311/python.exe"
V=$1; S=$2
if [ "$V" = "A1" ]; then R=0.0; else R=0.2; fi
D=outputs/E0/L14_${V}_90ep_seed${S}; LOG=outputs/E0/L14_${V}_90ep_seed${S}.log
mkdir -p $D
n=0
while [ ! -f $D/train_log.json ] && [ $n -lt 20 ]; do
  "$PY" scripts/train.py --config configs/base.yaml --out $D --set model.name=ViT-L-14 train.seed=$S train.epochs=90 train.steps_per_epoch=200 train.val_every=5 train.max_minutes=95 train.workers=2 train.val_videos=200 data.paired_frac=0.5 data.recon_frac=$R model.use_eraser=false erasure.enabled=false >> $LOG 2>&1
  n=$((n+1))
done
[ -f $D/train_log.json ] || exit 1
SETS="ffpp_test ffpp_faceshifter celebdf dfdcp dfdc wild aligned_224 aligned_512 $(cat outputs/audit_sets.txt)"
"$PY" scripts/08_evaluate_all.py --ckpt $D/best.pt --sets $SETS >> $LOG 2>&1
"$PY" scripts/40_robustness_calibration.py $D >> $LOG 2>&1
