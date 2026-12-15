#!/usr/bin/env bash
# Phase 4 / E4: score every detector on the border-masked and face-only views of the E4 frame pool (scripts/93_view_eval.py).
# Skips a detector whose predictions exist.   bash scripts/94_e4_run.sh
set -e
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore SANECLIP_MAX_WORKERS=2
py -3.11 scripts/93_view_eval.py --step pool
for VIEW in border_const center; do
  export SANECLIP_EVAL_VIEW=$VIEW SANECLIP_MANIFEST_DIR=outputs/phase4/e4/manifests SANECLIP_EVAL_OUT=outputs/phase4/e4/$VIEW
  run() { local tag=$1; shift; ls outputs/phase4/e4/$VIEW/$tag/preds_e4pool.csv >/dev/null 2>&1 && { echo "skip $VIEW $tag"; return; }; py -3.11 "$@"; }
  py -3.11 scripts/93_view_eval.py --step own
  ls outputs/phase4/e4/$VIEW/univfd_knn/preds_e4pool.csv >/dev/null 2>&1 || py -3.11 scripts/93_view_eval.py --step univfd
  run sbi_ffc23 scripts/13_sbi_eval.py --sets e4pool
  for d in ucf srm spsl f3net core recce effnb4 capsule ffd cnnaug meso4 meso4incep; do
    run dfb_$d scripts/50_deepfakebench_eval.py --detector $d --sets e4pool
  done
  run xception_ffpp scripts/14_xception_eval.py --sets e4pool
  run forada_ffpp scripts/12_forada_eval.py --sets e4pool
  run effort_ffpp scripts/11_effort_eval.py --sets e4pool
done
unset SANECLIP_EVAL_VIEW SANECLIP_MANIFEST_DIR SANECLIP_EVAL_OUT
py -3.11 scripts/93_view_eval.py --step compare
echo E4 DONE
