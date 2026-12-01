#!/usr/bin/env bash
# GPU benchmark with external model and token owners. Run after ./setup.
set -euo pipefail
cd "$(dirname "$0")/../.."
run=$(realpath -m "${1:-build/gpt2-onehot}")
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2
python_bin=${PYTHON_BIN:-python3}
for size in small medium large; do
  dir="$run/$size"
  mkdir -p "$dir"
  env -u VIRTUAL_ENV ./src/mc "src/gpt2-$size.py" --external-inputs -o "$dir/model.mplan"
  OMP_NUM_THREADS=4 "$python_bin" experiments/gpt2-embedding/measure.py plain --size "$size" --data "$dir/data"
  OMP_NUM_THREADS=8 "$python_bin" experiments/gpt2-embedding/measure.py mpc --size "$size" --data "$dir/data" \
    --plan "$dir/model.mplan" --results "$dir/results"
done
