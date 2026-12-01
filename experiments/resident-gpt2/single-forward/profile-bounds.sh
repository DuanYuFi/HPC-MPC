#!/usr/bin/env bash
# Compute P2 boundaries from this run's HAL / PPHLO and verify the deployed plan.
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
size=${1:?usage: profile-bounds.sh small|medium|small-one-block PLAN_DIR [PROTOCOL_JSON]}
plan=$(realpath "${2:?missing plan directory}")
profile=()
if [[ -n "${3:-}" ]]; then profile+=("$(realpath "$3")"); fi
model=src/gpt2-$size.py
case "$size" in
  small) depth=12;;
  medium) depth=24;;
  small-one-block) depth=1; model=$here/one-block.py;;
  *) exit 2;;
esac
opt=${GPU_MPC_OPT:-$root/bazel-bin/src/pphlo_to_hal/native/gpu-mpc-opt}
if [[ ! -x "$opt" ]]; then opt=$root/build/hal-tools/gpu-mpc-opt; fi
compiler=${RESIDENT_COMPILER:-$root/bazel-bin/experiments/resident-gpt2/compiler}
dest=$plan/profile
mkdir -p "$dest"
work=$(mktemp -d "$dest/.mapping.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$root"
reproduces_hal() {
  "$opt" - --protocol "${profile[0]:-aby3}" < "$work/model.pphlo.mlir" > "$work/reproduced.mlir" &&
    cmp -s "$plan/model.hal.mlir" "$work/reproduced.mlir"
}
if [[ -n "${PROFILE_PPHLO:-}" ]] && cp "$PROFILE_PPHLO" "$work/model.pphlo.mlir" && reproduces_hal; then
  :
else
  env -u VIRTUAL_ENV ./src/mc "${MODEL_SOURCE:-$model}" --emit pphlo -o "$work/model.pphlo.mlir"
  reproduces_hal || { echo 'PPHLO does not reproduce the measured HAL byte for byte' >&2; exit 1; }
fi
python3 "$here/profile-markers.py" "$work/model.pphlo.mlir" "$plan/model.hal.mlir" "$work" "$depth"
mkdir "$work/tag"
"$compiler" "$work/tag.hal.mlir" "$work/tag" "${profile[@]}"
"${CXX:-c++}" -std=c++17 -O2 -I"$root" "$here/profile-map.cc" -o "$work/map"
"$work/map" "$plan/raw/P2.mplan" "$work/tag/P2.mplan" "$work/labels.txt" "$work/bounds.txt"
PYTHONPATH=src python3 - "$plan" "$work" "$size" "$depth" <<'PY'
import json, sys
from pathlib import Path
from plan_set import digest, unpack
plan, work = map(Path, sys.argv[1:3])
rank, _ = unpack(plan / "plans/P2.mplan", work / "deployed.raw")
if rank != 1 or digest(plan / "raw/P2.mplan") != digest(work / "deployed.raw"):
    raise ValueError("deployed P2 payload differs from checked raw plan")
bounds = (work / "bounds.txt").read_text().splitlines()
files = [plan / "plans/P2.mplan", plan / "model.hal.mlir", work / "model.pphlo.mlir", work / "bounds.txt"]
meta = dict(size=sys.argv[3], layers=int(sys.argv[4]), original_commands=int(bounds[-1].split()[0]),
            first_event_at_command=int(bounds[0].split()[0]), intervals=len(bounds)-1,
            sha256={p.name: digest(p).hex() for p in files})
(work / "mapping.json").write_text(json.dumps(meta, indent=2) + "\n")
PY
mv "$work"/{model.pphlo.mlir,labels.txt,bounds.txt,mapping.json} "$dest/"
