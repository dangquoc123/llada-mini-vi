#!/bin/bash
# E2 trên Truyện Kiều đầy đủ (cần data/kieu/): huấn luyện MDM + ARM rồi chấm hỏi xuôi/ngược.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
log() { echo "=== $* $(date)"; }

for kind in mdm arm; do
  log "kieu_${kind}_m"
  $PY scripts/train.py --kind $kind --size m --task kieu --len 96 --steps 4000 --eval_every 500 --resume
done
log "chấm E2"
$PY scripts/exp_reversal.py
log "XONG E2"
