#!/bin/bash
# E2 trên Truyện Kiều đầy đủ (cần data/kieu/).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
for kind in mdm arm; do
  echo "=== kieu_${kind}_m $(date)"
  $PY scripts/train.py --kind $kind --size m --task kieu --len 96 --steps 4000 --eval_every 500 --resume
done
$PY scripts/exp_reversal.py
echo "XONG E2 $(date)"
