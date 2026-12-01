"""Exercise three independent CUDA graph workers. Use --model-dir for the compiled logits plan."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCALE = 1 << 18


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def session(model, folder, cases, *, probe=None, fail=False):
    folder.mkdir()
    manifest = []
    for i, (p1, p2) in enumerate(cases):
        manifest.append(dict(p1_inputs=str(p1), p2_inputs=str(p2), output=f"{i}.bin"))
    if fail:
        (folder / "2.bin").write_bytes(b"previous result")
    save(folder / "batches.json", manifest)
    args = [ROOT / "deploy/parties/local-run", model.with_suffix(".mplan"), "--timings", folder / "metrics.json",
            "--batch-manifest", folder / "batches.json", "--timeout", "60"]
    env = os.environ.copy()
    if probe:
        args.extend(["--trace-dir", folder])
        env.update(LD_PRELOAD=str(probe), ABY3_TEST_TRACE=str(folder), ABY3_TEST_DELAY="1")
    if fail:
        env["ABY3_TEST_EXIT"] = "1"
    run = subprocess.run(args, env=env, capture_output=True, text=True, timeout=80)
    if fail:
        assert run.returncode and "P2 exited with status 42" in run.stderr, run.stderr
        assert (folder / "2.bin").read_bytes() == b"previous result"
        for log in folder.glob("P*.log"):
            pid = re.search(r"pid=(\d+)", log.read_text())[1]
            assert not Path("/proc", pid).exists(), pid
        return
    if run.returncode:
        raise RuntimeError(run.stderr)
    report = json.loads((folder / "metrics.json").read_text())
    rows = report["batches"]
    assert len(rows) == len(cases) and all(r["e2e_ms"] >= 0 for r in rows)
    assert rows[0]["prg_base"] == 0
    for a, b in zip(rows, rows[1:]):
        assert a["prg_base"] + a["prg_blocks"] == b["prg_base"]
    return report


def verify_trace(folder, report):
    observed = []
    for rank in range(3):
        pid = re.search(r"pid=(\d+)", (folder / f"P{rank+1}.log").read_text())[1]
        events = [(int(t), name) for t, name in
                  (line.split() for line in (folder / f"{pid}.trace").read_text().splitlines())]
        # Positive controls establish that both observers were active during setup.
        assert any(name.startswith("socket.") for _, name in events)
        assert sum(name.startswith("cudaGraphInstantiate") for _, name in events) == 1
        assert sum(name.startswith("cudaGraphUpload") for _, name in events) == 1
        assert any(name.startswith("cudaGraphAddKernelNode") for _, name in events)
        assert not any("StreamBeginCapture" in name for _, name in events)
        calls = []
        for row in report["batches"]:
            start, end = row["worker_host_windows_ns"][rank]
            batch = [name for t, name in events if start <= t <= end]
            assert len(batch) == 2 and batch[0].startswith("cudaGraphLaunch") and (
                batch[1].startswith("cudaStreamSynchronize")), (rank, batch)
            calls.append(batch)
        # Catch work shifted between the locally timed batch windows as well.
        start = report["batches"][0]["worker_host_windows_ns"][rank][0]
        end = report["batches"][-1]["worker_host_windows_ns"][rank][1]
        assert [name for t, name in events if start <= t <= end] == sum(calls, [])
        observed.append(calls)
    return observed


def small_model(work, name, length, identity):
    typ = f"tensor<{length}xf32, #hal.A>"
    args = [("x", "P2")] if identity else [("x", "P2"), ("y", "P1")]
    bindings = [dict(position=i, name=n, owner=p, shape=[length], dtype="float32")
                for i, (n, p) in enumerate(args)]
    signature = ", ".join(f"%arg{i}: {typ}" for i in range(len(args)))
    body = "" if identity else (f'    %a = "hal.add_aa"(%arg0, %arg1) : ({typ}, {typ}) -> {typ}\n'
                                 f'    %b = "hal.add_aa"(%a, %arg0) : ({typ}, {typ}) -> {typ}\n')
    model = work / name
    hal = model.with_suffix(".hal")
    hal.write_text(f'module attributes {{hal.protocol = "aby3", hal.target = "FM64/fxp18", '
                   f'hal.version = 2 : i64}} {{\n  func.func @main({signature}) -> {typ} {{\n'
                   f'{body}    return {"%arg0" if identity else "%b"} : {typ}\n  }}\n}}\n')
    save(model.with_suffix(".json"), dict(hal_sha256=hashlib.sha256(hal.read_bytes()).hexdigest(),
                                         arguments=bindings))
    subprocess.run([ROOT / "src/mc", hal, "--input-bindings", model.with_suffix(".json")], check=True)
    return model


def small_tests(work, probe):
    samples = np.array([0, -0., 1.75/SCALE, -1.75/SCALE, -.1, .1, 2**44, -2**44,
                        np.inf, -np.inf, np.nan, 1, -1], np.float32)
    model = small_model(work, "identity", len(samples), True)
    data = work / "edges"
    data.mkdir()
    samples.tofile(data / "x.bin")
    session(model, work / "codec", [(data, data)])
    expected = [0 if np.isnan(x) else (2**62-1 if x >= 2**44 else
                -2**62 if x <= -2**44 else int(float(x)*SCALE)) for x in samples]
    np.testing.assert_array_equal(np.fromfile(work / "codec/0.bin", np.float32),
                                  np.array(expected, np.float64).astype(np.float32) / SCALE)
    n = 8193
    model = small_model(work, "multi", n, False)
    cases, expected = [], []
    for i in range(12):
        data = work / f"small-{i}"
        data.mkdir()
        x = (np.arange(n, dtype=np.float32) - 100*i) / 16
        y = (np.arange(n, dtype=np.float32)[::-1] - 33*i) / 8
        x.tofile(data / "x.bin")
        y.tofile(data / "y.bin")
        cases.append((data, data))
        expected.append(2*x+y)
    folder = work / "stagger"
    report = session(model, folder, cases, probe=probe)
    for i, value in enumerate(expected):
        np.testing.assert_array_equal(np.fromfile(folder / f"{i}.bin", np.float32), value)
    observed = verify_trace(folder, report)
    session(model, work / "failure", cases, probe=probe, fail=True)
    return dict(codec_cases=len(samples), delayed_batches=len(cases), worker_exit=42,
                signals=report["signals"], calls_per_worker=[len(v) for v in observed])


def mlp_inputs(work):
    from aby3_mlp import examples
    for p in ("P1", "P2"):
        (work / p).mkdir()
    examples(work)
    p1, p2 = work / "P1", work / "P2"
    x = np.fromfile(p2 / "input0.bin", np.float32).reshape(128, 784)
    reverse = work / "reversed"
    reverse.mkdir()
    x[::-1].tofile(reverse / "input0.bin")
    variants = []
    for name in ("weight", "bias"):
        dst = work / name
        shutil.copytree(p1, dst)
        target = dst / f"fc2.{name}.bin"
        arr = np.fromfile(target, np.float32)
        arr *= -1
        arr.tofile(target)
        variants.append(dst)
    return [(p1, p2), (p1, reverse), (variants[0], p2), (variants[1], p2)]


def mlp_reference(case):
    p1, p2 = case
    def read(name, shape):
        return np.fromfile(p1 / (name + ".bin"), np.float32).reshape(shape).astype(np.float64)
    x = np.fromfile(p2 / "input0.bin", np.float32).reshape(128, 784).astype(np.float64)
    w1, b1 = read("fc1.weight", (128, 784)), read("fc1.bias", 128)
    w2, b2 = read("fc2.weight", (10, 128)), read("fc2.bias", 10)
    plain = np.maximum(x @ w1.T + b1, 0) @ w2.T + b2
    def enc(a):
        return (a*SCALE).astype(np.int64)
    first = enc(x) @ enc(w1).T // SCALE + enc(b1)
    fixed = np.maximum(first, 0) @ enc(w2).T // SCALE + enc(b2)
    norm = np.abs(w2).sum(1)
    return plain, fixed, 2*(norm+1)/SCALE, np.ceil(norm)+1


def check_logits(folder, cases):
    refs = {case: mlp_reference(case) for case in set(cases)}
    max_error = 0.
    for i, case in enumerate(cases):
        plain, fixed, bound, fixed_bound = refs[case]
        actual = np.fromfile(folder / f"{i}.bin", np.float32).reshape(128, 10).astype(np.float64)
        error = np.abs(actual-plain)
        assert np.all(error <= bound), (i, error.max())
        assert np.all(np.abs(np.rint(actual*SCALE)-fixed) <= fixed_bound), i
        max_error = max(max_error, error.max())
    return max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="contains logits.mplan")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "build/graph-acceptance")
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=args.artifacts)).resolve()
    print(work, flush=True)
    probe = work / "probe.so"
    cuda = Path(os.getenv("CUDA_HOME", "/usr/local/cuda-12.9"))
    cupti = Path(os.getenv("CUPTI_ROOT", cuda))
    subprocess.run(["g++", "-std=c++17", "-shared", "-fPIC", ROOT / "tests/mc/graph_probe.cc",
                    "-I"+str(cuda/"include"), "-I"+str(cupti/"include"), "-L"+str(cupti/"lib64"),
                    "-Wl,-rpath,"+str(cupti/"lib64"),
                    "-lcupti", "-ldl", "-o", probe], check=True)
    summary = small_tests(work, probe)
    cases = mlp_inputs(work)*2
    folder = work / "mlp"
    report = session(args.model_dir.resolve() / "logits", folder, cases, probe=probe)
    observed = verify_trace(folder, report)
    summary.update(mlp_batches=len(cases), mlp_max_abs_error=check_logits(folder, cases),
                   mlp_graph_launches=sum(map(len, observed)),
                   cpu_socket_calls_in_replay=0, intermediate_cuda_calls=0)
    save(work / "acceptance.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
