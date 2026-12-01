"""Compile identical models along independent paths, then exercise their GPU plans."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from aby3_graph import check_logits, mlp_inputs, mlp_reference, session
from aby3_mlp import ROOT


def compile_mc(*args, cwd=None, error=None):
    result = subprocess.run([ROOT / "src/mc", *args], cwd=cwd, capture_output=True, text=True)
    if error:
        assert result.returncode and error in result.stderr, result.stderr
    elif result.returncode:
        raise RuntimeError(result.stderr)


def digests(directory):
    return [hashlib.sha256((directory / f"P{i}.mplan").read_bytes()).hexdigest() for i in (1, 2, 3)]


def three_routes(work, task, label):
    work.mkdir()
    direct = work / (label + ".mplan")
    pp = work / (label + ".pphlo.mlir")
    hal = work / (label + ".hal.mlir")
    compile_mc(task, "--protocol", "aby3", "-o", direct)
    compile_mc(task, "--emit", "pphlo", "-o", pp)
    assert "mpc.owner" in pp.read_text() and "hal.protocol" not in pp.read_text()
    compile_mc(task, "--protocol", "aby3", "--emit", "hal", "-o", hal)
    from_pp = work / "from-pphlo.mplan"
    compile_mc(pp, "--protocol", "aby3", "-o", from_pp)
    compiled_hal = work / "via-pphlo.hal.mlir"
    compile_mc(pp, "--protocol", "aby3", "--emit", "hal", "-o", compiled_hal)
    solo = work / "isolated"
    solo.mkdir()
    shutil.copy(hal, solo / hal.name)
    assert list(solo.iterdir()) == [solo / hal.name]
    compile_mc(hal.name, cwd=solo)
    plans = [direct, from_pp, solo / direct.name]
    with gzip.open(direct / "P1.mplan", "rb") as stream:
        assert stream.read(5) == b"MPLAN"
    checksums = digests(direct)
    assert len(set(checksums)) == 3
    assert all(digests(path) == checksums for path in plans)
    raw = [gzip.decompress((direct / f"P{i}.mplan").read_bytes()) for i in (1, 2, 3)]
    assert [p[7] for p in raw] == [0, 1, 2]
    assert len({p[8:104] for p in raw}) == 1
    assert b"fc1.weight" in raw[0] and all(b"fc1.weight" not in p for p in raw[1:])
    assert b"input0" in raw[1] and all(b"input0" not in p for p in (raw[0], raw[2]))
    return plans


def missing_bindings(work):
    # Both arguments have identical types. Reverse their ABI order and their
    # owners, preserving identity through a noncommutative expression.
    task = work / "external.mlir"
    tensor = "tensor<8x!pphlo.secret<f32>>"
    task.write_text(f"func.func @main(%y: {tensor}, %x: {tensor}) -> {tensor} {{\n"
                    f"  %r = pphlo.subtract %x, %y : {tensor}\n  return %r : {tensor}\n}}")
    hal = work / "external.hal"
    compile_mc(task, "--emit", "hal", "-o", hal)
    compile_mc(hal, error="argument 0")
    entries = [dict(position=0, name="y", owner="P2"), dict(position=1, name="x", owner="P1")]
    binding = work / "bindings.json"
    binding.write_text(json.dumps(dict(arguments=entries, hal_sha256="bad")))
    compile_mc(hal, "--input-bindings", binding, error="different HAL")
    binding.write_text(json.dumps(dict(arguments=entries, hal_sha256=hashlib.sha256(hal.read_bytes()).hexdigest())))
    compile_mc(hal, "--input-bindings", binding)
    binding.write_text(json.dumps(dict(arguments=entries)))
    annotated = work / "bound.hal"
    compile_mc(task, "--input-bindings", binding, "--emit", "hal", "-o", annotated)
    conflicting = [dict(position=1, owner="P2")]
    binding.write_text(json.dumps(dict(arguments=conflicting)))
    compile_mc(annotated, "--input-bindings", binding, error="conflicting mpc.owner")
    compile_mc(annotated)
    assert digests(annotated.with_suffix(".mplan")) == digests(hal.with_suffix(".mplan"))
    return annotated


def acceptance(work, gpu):
    work.mkdir(parents=True, exist_ok=True)
    bound = missing_bindings(work)
    plans = {}
    for name, task in [("logits", "first_example_logits.py"), ("digits", "first_example.py")]:
        plans[name] = three_routes(work/name, ROOT/"src"/task, name)
        print(name, digests(plans[name][0]), flush=True)
    if not gpu:
        return
    cases = mlp_inputs(work)
    for name, paths in plans.items():
        legacy = work / f"{name}-uncompressed.mplan"
        legacy.mkdir()
        for p in paths[0].glob("P*.mplan"):
            (legacy / p.name).write_bytes(gzip.decompress(p.read_bytes()))
        for i, plan in enumerate([*paths, legacy]):
            out = work / f"{name}-{i}"
            session(plan, out, cases)
            if name == "logits":
                check_logits(out, cases)
            else:
                for j, case in enumerate(cases):
                    plain, _, bound_float, _ = mlp_reference(case)
                    got = np.fromfile(out/f"{j}.bin", np.int64)
                    # A changed bias can put two logits inside the ABY3 truncation tolerance.
                    best = plain.argmax(1)
                    score = plain[np.arange(len(best)), got]
                    assert np.all(plain.max(1)-score <= 2*bound_float.max())
                    if j == 0:
                        np.testing.assert_array_equal(got, best)
    owners = [work/"P1", work/"P2"]
    a = np.arange(8, dtype=np.float32)
    a.tofile(owners[0]/"x.bin")
    (2*a).tofile(owners[1]/"y.bin")
    session(bound, work/"swapped", [owners])
    np.testing.assert_array_equal(np.fromfile(work/"swapped/0.bin",np.float32), -a)
    compile_mc(bound, "--external-inputs", error="external-owner experiments require")

    ties = work / "ties.mplan"
    compile_mc(ROOT/"tests/mc/programs/torch_argmax.py", "-o", ties)
    scores = np.full((128,10), -2, np.float32)
    scores[::2, [2,7]] = 3
    tie_inputs = work/"tie-inputs"
    tie_inputs.mkdir()
    scores.tofile(tie_inputs/"input0.bin")
    session(ties, work/"tie-out", [(owners[0], tie_inputs)])
    np.testing.assert_array_equal(np.fromfile(work/"tie-out/0.bin",np.int64), scores.argmax(1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--artifacts", type=Path, default=ROOT/"build/plan-acceptance")
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=args.artifacts)).resolve()
    print(directory, flush=True)
    acceptance(directory, args.gpu)
