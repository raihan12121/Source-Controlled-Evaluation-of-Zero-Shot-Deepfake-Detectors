#!/usr/bin/env bash
# Phase 3.1, all sets: score the 16 external detectors on the official-geometry crops of scripts/89 at their official input
# size (one pooled manifest of unique crops; scripts/91 splits the predictions back into sets).
#   bash scripts/90_official_eval_all.sh     -> outputs/phase3/official_all/scores/<method>/preds_all_{dfb,sbi}.csv
set -e
cd "$(dirname "$0")/.."
export SANECLIP_MANIFEST_DIR=outputs/phase3/official_all/manifests SANECLIP_MAX_WORKERS=2 PYTHONWARNINGS=ignore
export SANECLIP_EVAL_OUT=outputs/phase3/official_all/scores
run() {  # size tag script args...   (skips a detector whose predictions already exist)
  local size=$1 tag=$2; shift 2
  ls outputs/phase3/official_all/scores/$tag/preds_all_*.csv >/dev/null 2>&1 && { echo "skip $tag"; return; }
  SANECLIP_EVAL_SIZE=$size py -3.11 "$@"
}
run 380 sbi_ffc23 scripts/13_sbi_eval.py --sets all_sbi
for d in ucf srm spsl f3net core recce effnb4 capsule ffd cnnaug meso4 meso4incep; do
  run 256 dfb_$d scripts/50_deepfakebench_eval.py --detector $d --sets all_dfb
done
run 256 xception_ffpp scripts/14_xception_eval.py --sets all_dfb
run 256 forada_ffpp scripts/12_forada_eval.py --sets all_dfb
run 224 effort_ffpp scripts/11_effort_eval.py --sets all_dfb
echo ALL DONE
