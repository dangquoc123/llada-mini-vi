#!/bin/bash
# E2 trên 800 câu đầu Truyện Kiều (Kiều-400).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
echo "=== kieu400_arm_m $(date)"
$PY scripts/train.py --kind arm --size m --task kieu400 --len 96 --steps 4000 --eval_every 1000 --resume
echo "=== kieu400_mdm_m $(date)"
$PY scripts/train.py --kind mdm --size m --task kieu400 --len 96 --steps 20000 --eval_every 1000 --resume
$PY scripts/exp_reversal.py --data kieu400
echo "XONG E2-KIEU400 $(date)"
