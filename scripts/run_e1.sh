#!/bin/bash
# E1: 4 cỡ x {MDM, ARM} trên Wikipedia, sau đó đo NLL test và chạy E3.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
for size in xs s m l; do
  steps=6000; [ "$size" = "l" ] && steps=4000
  for kind in mdm arm; do
    echo "=== wiki_${kind}_${size} ($steps bước) $(date)"
    $PY scripts/train.py --kind $kind --size $size --task wiki --steps $steps --resume
  done
done
$PY scripts/eval_nll.py
$PY scripts/exp_sampling.py
echo "XONG E1+E3 $(date)"
