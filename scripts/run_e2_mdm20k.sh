#!/bin/bash
# E2, Kiều đầy đủ: học tiếp MDM lên 20.000 bước rồi chấm lại riêng MDM.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
log() { echo "=== $* $(date)"; }

log "kieu_mdm_m → 20000 bước"
$PY scripts/train.py --kind mdm --size m --task kieu --len 96 --steps 20000 --eval_every 1000 --resume
log "chấm lại MDM"
$PY scripts/exp_reversal.py --only mdm
log "XONG E2-MDM20K"
