#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
ctx=$(mktemp -d)
trap 'rm -rf "$ctx"' EXIT
cp deploy/parties/Dockerfile src/{me,plan_set.py,party_network.py} build/me/plan-worker "$ctx/"
cp -L "${CUDA_HOME:-/usr/local/cuda}/lib64/libcudart.so.12" "$ctx/"
docker build --build-arg "BASE=${BASE:-ubuntu:24.04}" -t gpu-mpc-me:local "$ctx"
