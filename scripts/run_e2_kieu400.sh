#!/bin/bash
# E2 trên 800 câu đầu Truyện Kiều (Kiều-400): ARM 4k bước, MDM 20k bước, rồi chấm.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
log() { echo "=== $* $(date)"; }

log "kieu400_arm_m"
$PY scripts/train.py --kind arm --size m --task kieu400 --len 96 --steps 4000 --eval_every 1000 --resume
log "kieu400_mdm_m"
$PY scripts/train.py --kind mdm --size m --task kieu400 --len 96 --steps 20000 --eval_every 1000 --resume
log "chấm E2 (kieu400)"
$PY scripts/exp_reversal.py --data kieu400
log "XONG E2-KIEU400"
