#!/usr/bin/env bash
# Install the executor's prebuilt kernels for V100 and A100.
set -euo pipefail
cd "$(dirname "$0")/../.."
cuda=${CUDA_HOME:-/usr/local/cuda-12.9}
mkdir -p build/me
nvshmem=${NVSHMEM_HOME:-$PWD/build/nvshmem-3.3.9/nvidia/nvshmem}
if [[ ! -f "$nvshmem/include/non_abi/nvshmem_version.h" ]]; then
  if [[ -n "${NVSHMEM_HOME:-}" ]]; then
    echo "NVSHMEM_HOME must contain NVSHMEM 3.3.9 headers" >&2
    exit 1
  fi
  uv pip install --no-deps --target build/nvshmem-3.3.9 \
    --index-url "${GPU_MPC_PYPI_INDEX:-https://mirrors.aliyun.com/pypi/simple}" nvidia-nvshmem-cu12==3.3.9
fi
tmp=$(mktemp build/me/.plan-worker.XXXXXXXX)
trap 'rm -f "$tmp"' EXIT
"$cuda/bin/nvcc" -std=c++17 -O2 --cudart shared \
  -gencode arch=compute_70,code=sm_70 -gencode arch=compute_80,code=sm_80 \
  -I"$nvshmem/include" -I. src/protocols/aby3/PlanWorker.cu src/protocols/aby3/Party.cc \
  -L"$cuda/lib64/stubs" -lcuda -Xlinker -rpath -Xlinker "$cuda/lib64" -o "$tmp"
chmod 755 "$tmp"
mv "$tmp" build/me/plan-worker
