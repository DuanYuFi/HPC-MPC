"""Check arithmetic one-hot followed by arithmetic matmul on three GPUs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def compile_plans(work, n, d):
    ids = "tensor<16xi64, #hal.A>"
    table = f"tensor<{n}x{d}xi64, #hal.A>"
    hot = f"tensor<16x{n}xi1, #hal.A>"
    result = f"tensor<16x{d}xi64, #hal.A>"
    hal = work / "onehot.hal.mlir"
    hal.write_text(f"""module attributes {{hal.protocol = "aby3", hal.target = "FM64/fxp18", hal.version = 2 : i64}} {{
  func.func @main(%ids: {ids} {{mpc.owner = "P2", mpc.name = "ids"}}, %w: {table} {{mpc.owner = "P1", mpc.name = "weights"}}) -> {result} {{
    %selector = "hal.one_hot_a"(%ids) {{depth = {n} : i64}} : ({ids}) -> {hot}
    %y = "hal.matmul_aa"(%selector, %w) : ({hot}, {table}) -> {result}
    return %y : {result}
  }}
}}""")
    subprocess.run([ROOT / "src/mc", hal, "-o", work / "onehot.mplan"], check=True)


def check_plans(work, n, d):
    import numpy as np
    rng = np.random.default_rng(61)
    weights = rng.bit_generator.random_raw(n*d).reshape(n, d)
    weightdir = work / "weights"
    weightdir.mkdir(exist_ok=True)
    weights.tofile(weightdir/"weights.bin")
    ids_cases = [np.arange(16) % n, np.full(16, n-1),
                 np.array([n-1, 0, 0, 1, 1, n-1, 2, 3, n-1, n-1, 0, 3, n-1, 1, 1, 0]),
                 np.array([n, -1, 0, n-1, n+1, 65536, -(1<<63), (1<<63)-1]*2)]
    manifest = work / "batches.json"
    expected = []
    batches = []
    for i, ids in enumerate(ids_cases):
        token = work/f"ids-{i}"
        token.mkdir(exist_ok=True)
        ids.astype(np.int64).tofile(token/"ids.bin")
        out = np.zeros((16,d), dtype=np.uint64)
        valid = (0 <= ids) & (ids < n)
        out[valid] = weights[ids[valid]]
        expected.append(out)
        batches.append(dict(p1_inputs=str(weightdir), p2_inputs=str(token), output=f"out-{i}.bin"))
    manifest.write_text(json.dumps(batches))
    subprocess.run([sys.executable, ROOT / "deploy/parties/local-run", work / "onehot.mplan",
                    "--batch-manifest", manifest, "--timeout", "300", "--timings",
                    work / "onehot.json"], check=True)
    for i, want in enumerate(expected):
        got = np.fromfile(work / f"out-{i}.bin", dtype=np.uint64).reshape(16, d)
        np.testing.assert_array_equal(got, want)
    print(f"onehot: {len(expected)} batches x {16*d} FM64 words exact", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["compile","test"])
    ap.add_argument("work", type=Path)
    ap.add_argument("--rows", type=int, default=50257)
    ap.add_argument("--width", type=int, default=3)
    opts = ap.parse_args()
    opts.work.mkdir(parents=True, exist_ok=True)
    (compile_plans if opts.action=="compile" else check_plans)(opts.work.resolve(), opts.rows, opts.width)
