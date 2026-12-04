#!/usr/bin/env bash
# Phase 4 / E3: score the E3 pool once per dose (and undegraded) with every detector (scripts/95_dose_response.py).
# Skips a detector whose predictions exist.   bash scripts/96_e3_run.sh
set -e
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore SANECLIP_MAX_WORKERS=2
py -3.11 scripts/95_dose_response.py --step pool
for SPEC in none jpeg:95 jpeg:85 jpeg:75 jpeg:60 jpeg:40 down:0.75 down:0.5 down:0.33; do
  TAG=${SPEC/:/}
  if [ "$SPEC" = none ]; then unset SANECLIP_EVAL_DEGRADE; else export SANECLIP_EVAL_DEGRADE=$SPEC; fi
  export SANECLIP_MANIFEST_DIR=outputs/phase4/e3/manifests SANECLIP_EVAL_OUT=outputs/phase4/e3/$TAG
  run() { local tag=$1; shift; ls outputs/phase4/e3/$TAG/$tag/preds_e3pool.csv >/dev/null 2>&1 && { echo "skip $TAG $tag"; return; }; py -3.11 "$@"; }
  py -3.11 scripts/95_dose_response.py --step own
  ls outputs/phase4/e3/$TAG/univfd_knn/preds_e3pool.csv >/dev/null 2>&1 || py -3.11 scripts/95_dose_response.py --step univfd
  run sbi_ffc23 scripts/13_sbi_eval.py --sets e3pool
  for d in ucf srm spsl f3net core recce effnb4 capsule ffd cnnaug meso4 meso4incep; do
    run dfb_$d scripts/50_deepfakebench_eval.py --detector $d --sets e3pool
  done
  run xception_ffpp scripts/14_xception_eval.py --sets e3pool
  run forada_ffpp scripts/12_forada_eval.py --sets e3pool
  run effort_ffpp scripts/11_effort_eval.py --sets e3pool
done
unset SANECLIP_EVAL_DEGRADE SANECLIP_MANIFEST_DIR SANECLIP_EVAL_OUT
py -3.11 scripts/95_dose_response.py --step compare
echo E3 DONE
