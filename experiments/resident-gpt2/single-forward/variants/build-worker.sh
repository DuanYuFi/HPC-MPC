#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
output=$(realpath -m "${1:?usage: build-worker.sh OUTPUT}")
mkdir -p "$(dirname "$output")"
work=$(mktemp -d "$(dirname "$output")/.variants.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
patch -s -o "$work/PlanWorker.cu" "$root/src/protocols/aby3/PlanWorker.cu" < "$here/transport-worker.patch"
patch -s -o "$work/MaskExchange.cuh" "$here/../../bitsliced/MaskExchange.cuh" < "$here/local-masks.patch"
WORKER_SOURCE="$work/PlanWorker.cu" MASK_EXCHANGE_HEADER="$work/MaskExchange.cuh" \
  bash "$here/../build-worker.sh" bitsliced "$output"
