#!/bin/sh
set -eu
opt=$1
filecheck=$2
input=$3
"$opt" "$input" -o "$TEST_TMPDIR/aby3.mlir"
"$filecheck" --check-prefix=ABY3 "$input" < "$TEST_TMPDIR/aby3.mlir"
"$opt" "$input" --protocol "$4" -o "$TEST_TMPDIR/min.mlir"
"$filecheck" --check-prefix=MIN "$input" < "$TEST_TMPDIR/min.mlir"
