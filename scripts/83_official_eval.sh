#!/usr/bin/env bash
# Phase 3.1: score the external detectors on the official-geometry Celeb-DF crops of scripts/82_official_crops.py.
#   v1_native   official geometry at the official input size (no 224 bottleneck)
#   v2_geom224  official geometry, but shrunk to 224 first and upsampled by the detector wrapper as in the paper's harness
# The paper's harness numbers (our crops) are in outputs/E0/<detector>/eval/celebdf.json.
#   bash scripts/83_official_eval.sh            -> outputs/phase3/official/{v1_native,v2_geom224}/<method>/
set -e
cd "$(dirname "$0")/.."
export SANECLIP_MANIFEST_DIR=outputs/phase3/official/manifests SANECLIP_MAX_WORKERS=2 PYTHONWARNINGS=ignore
run() {  # variant size script args...   (skips a detector whose result already exists)
  local variant=$1 size=$2; shift 2
  local tag; case "$1" in *50_deepfakebench*) tag="dfb_$3";; *14_xception*) tag=xception_ffpp;; *12_forada*) tag=forada_ffpp;;
    *11_effort*) tag=effort_ffpp;; *13_sbi*) tag=sbi_ffc23;; esac
  ls outputs/phase3/official/$variant/$tag/*.json >/dev/null 2>&1 && { echo "skip $variant $tag"; return; }
  SANECLIP_EVAL_OUT=outputs/phase3/official/$variant SANECLIP_EVAL_SIZE=$size py -3.11 "$@"
}
for v in v1_native v2_geom224; do
  if [ $v = v1_native ]; then s256=256; s224=224; s380=380; else s256=224; s224=224; s380=224; fi
  for d in ucf srm spsl f3net core recce effnb4 capsule ffd cnnaug meso4 meso4incep; do
    run $v $s256 scripts/50_deepfakebench_eval.py --detector $d --sets celebdf_dfb
  done
  run $v $s256 scripts/14_xception_eval.py --sets celebdf_dfb
  run $v $s256 scripts/12_forada_eval.py --sets celebdf_dfb
  run $v $s224 scripts/11_effort_eval.py --sets celebdf_dfb
  run $v $s380 scripts/13_sbi_eval.py --sets celebdf_sbi
done
echo ALL DONE
