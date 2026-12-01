#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
aes=${1:?usage: build-worker.sh scalar|bitsliced OUTPUT}
output=$(realpath -m "${2:?missing output worker path}")
cuda=${CUDA_HOME:-/usr/local/cuda}
nvshmem=${NVSHMEM_HOME:-$root/build/nvshmem-3.3.9/nvidia/nvshmem}
mkdir -p "$(dirname "$output")"
tmp=$(mktemp -d "$(dirname "$output")/.worker.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
patch -s -o "$tmp/Resident.cu" "${WORKER_SOURCE:-$root/src/protocols/aby3/PlanWorker.cu}" < "$here/../resident-worker.patch"
patch -s -o "$tmp/SingleForward.cu" "$tmp/Resident.cu" < "$here/alternating-tokens.patch"
include=()
case "$aes" in
  bitsliced)
    overlay="$tmp/include/src/protocols/aby3"
    mkdir -p "$overlay"
    cp "${MASK_EXCHANGE_HEADER:-$here/../bitsliced/MaskExchange.cuh}" "$overlay/MaskExchange.cuh"
    cp "$here/../bitsliced/Circuit.cuh" "$overlay/Circuit.cuh"
    include+=("-I$tmp/include")
    ;;
  scalar) ;;
  *) echo "unknown AES implementation: $aes" >&2; exit 2 ;;
esac
source="$tmp/SingleForward.cu"
if [[ "${PROFILE_WORKER:-0}" == 1 ]]; then
  (cd "$tmp" && python3 "$here/../profile/instrument.py" "$source")
  source="$tmp/ProfileWorker.cu"
fi
"$cuda/bin/nvcc" -std=c++17 -O2 --cudart shared \
  -gencode arch=compute_70,code=sm_70 -gencode arch=compute_80,code=sm_80 \
  "${include[@]}" -I"$root" -I"$nvshmem/include" "$source" "$root/src/protocols/aby3/Party.cc" \
  -L"$cuda/lib64/stubs" -lcuda -Xlinker -rpath -Xlinker "$cuda/lib64" -o "$tmp/worker"
python3 - "$tmp/worker" "$source" "$aes" "$tmp/build.json" "${MASK_EXCHANGE_HEADER:-$here/../bitsliced/MaskExchange.cuh}" "$root/src/protocols/aby3/MaskExchange.cuh" <<'PYINFO'
import hashlib
import json
from pathlib import Path
import sys
worker, source, aes, dest, bitsliced, scalar = sys.argv[1:]
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
Path(dest).write_text(json.dumps(dict(worker_sha256=sha(worker), source_sha256=sha(source),
    aes=aes, mask_header_sha256=sha(bitsliced if aes == "bitsliced" else scalar)), indent=2)+"\n")
PYINFO
mv "$tmp/worker" "$output"
mv "$tmp/build.json" "$output.build.json"
