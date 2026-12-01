#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
size=${1:?usage: compile.sh small|medium|large|small-one-block PLAN_DIR [PROTOCOL_JSON]}
dest=$(realpath -m "${2:?missing output directory}")
case "$size" in small|medium|large|small-one-block) ;; *) exit 2 ;; esac
profile=()
if [[ -n "${3:-}" ]]; then profile+=("$(realpath "$3")"); fi
cd "$root"
mkdir -p "$dest"
mkdir "$dest/raw"
model="${MODEL_SOURCE:-src/gpt2-$size.py}"
if [[ "$size" == small-one-block ]]; then
  model="${MODEL_SOURCE:-$here/one-block.py}"
  if [[ ${#profile[@]} == 0 ]]; then
    python3 - "$root/src/pphlo_to_hal/protocols/aby3.json" "$dest/profile.json" <<'PYCFG'
import json
from pathlib import Path
import sys
src, dst = map(Path, sys.argv[1:])
profile = json.loads(src.read_text())
profile["kernels"] = [k for k in profile["kernels"] if k["kernel"] not in ("one_hot_a", "gelu_a")]
dst.write_text(json.dumps(profile, indent=2) + "\n")
PYCFG
    profile+=("$dest/profile.json")
  fi
fi
compiler=${RESIDENT_COMPILER:-$root/bazel-bin/experiments/resident-gpt2/compiler}
if [[ ! -x "$compiler" && -z "${RESIDENT_COMPILER:-}" ]]; then
  bazel build //experiments/resident-gpt2:compiler
fi
env -u VIRTUAL_ENV ./src/mc "$model" --emit hal \
  --protocol "${profile[0]:-aby3}" --bindings "$dest/binds.json" -o "$dest/model.hal.mlir"
"$compiler" "$dest/model.hal.mlir" "$dest/raw" "${profile[@]}"
PYTHONPATH=src python3 - "$dest" <<'PY'
from pathlib import Path
import sys
from plan_set import publish_set
work = Path(sys.argv[1])
publish_set(work/'raw', work/'staged', work/'plans')
PY
