#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$root"
case "$#:${1:-}" in
    0:) set -- //:gpu-mpc-opt ;;
    1:--with-reference) set -- //:gpu-mpc-opt //:aby3-check ;;
    *) echo "usage: build_hal_tools.sh [--with-reference]" >&2; exit 2 ;;
esac
if [ "$(uname -sm)" = 'Linux x86_64' ] && ! grep -qw avx /proc/cpuinfo; then
    jvm_flag=--host_jvm_args=-XX:UseAVX=0
else
    jvm_flag=
fi
if [ -n "${BAZEL_OUTPUT_USER_ROOT:-}" ]; then
    bazel $jvm_flag "--output_user_root=$BAZEL_OUTPUT_USER_ROOT" build "$@"
else
    bazel $jvm_flag build "$@"
fi
mkdir -p build/hal-tools
install -m 755 bazel-bin/src/pphlo_to_hal/native/gpu-mpc-opt build/hal-tools/gpu-mpc-opt
if [ "$#" -eq 2 ]; then
    install -m 755 bazel-bin/src/pphlo_to_hal/hal_reference/check build/hal-tools/check
fi
