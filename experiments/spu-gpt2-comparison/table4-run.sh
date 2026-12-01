#!/bin/bash
set -eu
cd "$(dirname "$0")"
suite=$PWD
build=/root/projects/GPU-MPC/build
work=$build/spu-gpt2-comparison
cuda=$build/spu-gpt2-cuda-comparison
export PYTHONPATH="$cuda/python" LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64
export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu YACL_NUM_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
"$work/jax-venv/bin/python" "$suite/spu_cuda.py" --config "$cuda/upstream-3pc.json" --work "$work" --output "$suite/out" --gpus 0 1 2 --steps 10 --batches 9 --threads 16
