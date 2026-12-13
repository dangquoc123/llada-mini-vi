#!/bin/bash
# E2, Kiều đầy đủ: học tiếp MDM lên 20.000 bước rồi chấm lại MDM.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
echo "=== kieu_mdm_m → 20000 bước $(date)"
$PY scripts/train.py --kind mdm --size m --task kieu --len 96 --steps 20000 --eval_every 1000 --resume
$PY scripts/exp_reversal.py --only mdm
echo "XONG E2-MDM20K $(date)"
