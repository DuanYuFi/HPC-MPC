#!/usr/bin/env bash
# Run on a100-test-host after building gpu-mpc-opt and the GPU workers.
set -euo pipefail
cd "$(dirname "$0")/../.."
run=$(realpath -m "${1:-build/gelu-comparison}")
py=${PYTHON_BIN:-.venv/bin/python}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2
for size in small medium; do
  dir="$run/$size"
  mkdir -p "$dir"
  ./src/mc "src/gpt2-$size.py" --emit pphlo -o "$dir/model.pphlo.mlir"
  OMP_NUM_THREADS=4 "$py" experiments/gpt2-embedding/measure.py plain \
    --size "$size" --data "$dir/data" --batches 10
  for mode in tanh bolt bolt-shared puma puma-shared; do
    out="$dir/$mode"
    mkdir -p "$out"
    "$py" experiments/gelu/benchmark_profile.py "$mode" "$out/profile.json"
    ./src/mc "$dir/model.pphlo.mlir" --external-inputs --protocol "$out/profile.json" -o "$out/model.mplan"
    OMP_NUM_THREADS=8 "$py" experiments/gpt2-embedding/measure.py mpc --size "$size" \
      --launcher-python /usr/bin/python3 --data "$dir/data" --plan "$out/model.mplan" \
      --results "$out" --batches 10
  done
done
"$py" experiments/gelu/check_operator.py > "$run/boundaries.log"
"$py" experiments/gelu/check_logits.py "$run" > "$run/fp32-check.json"
"$py" experiments/gelu/collect.py "$run" "$run/results.json"
