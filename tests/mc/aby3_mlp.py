"""Three independent parties, owner-side inputs, and directed P2 output."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCALE = 1 << 18
MSG = re.compile(r"msg=(\d+) P(\d)->P(\d) bytes=(\d+)")


def examples(work):
    import sys
    import torch
    sys.path.insert(0, str(ROOT / "src"))
    from first_example import TwoLayerMLP

    model = TwoLayerMLP().eval()
    rng = np.random.default_rng(9847)

    def tensor(shape, denominator):
        magnitudes = rng.integers(1, 33, size=shape)
        signs = rng.choice([-1, 1], size=shape)
        return torch.from_numpy((magnitudes * signs).astype(np.float32) / denominator)

    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(tensor(tuple(param.shape), 256 if name.startswith("fc1") else 64))
            param.numpy().tofile(work / "P1" / (name + ".bin"))
        samples = tensor((256, 1, 28, 28), 2048)
        plain = model(samples)
        norm = model.fc2.weight.abs().sum(1).numpy().astype(np.float64)
        # Each TruncPrSp rounding error is below one encoded unit. ReLU is 1-Lipschitz. Inputs and weights are dyadic.
        bound = (norm + 1) / SCALE
        scores = plain.topk(2).values
        indices = torch.where(scores[:, 0] - scores[:, 1] > 2 * bound.max())[0][:128]
        assert indices.numel() == 128
        x = samples[indices]
        plain = model(x).numpy()
        x.numpy().tofile(work / "P2/input0.bin")
        enc = lambda t: (t.detach().numpy().astype(np.float64) * SCALE).astype(np.int64)
        first = enc(x.flatten(1)) @ enc(model.fc1.weight).T // SCALE + enc(model.fc1.bias)
        assert first.min() < 0 < first.max()
        raw = np.maximum(0, first) @ enc(model.fc2.weight).T
        fixed = raw // SCALE + enc(model.fc2.bias)
        assert len(np.unique(plain.argmax(1))) > 1
        # The magnitude of truncation relative to a floor oracle is at most
        # one encoded unit per layer, plus rounding as fc2 crosses a grid line.
        fixed_bound = np.ceil(norm).astype(np.int64) + 1
        return plain, fixed, bound, fixed_bound


def compile_model(source, work, name):
    hal = work / (name + ".hal")
    bindings = work / (name + ".json")
    opt = ROOT / "bazel-bin/src/pphlo_to_hal/native/gpu-mpc-opt"
    subprocess.run([ROOT / "src/mc", source, "--emit", "hal", "--bindings", bindings, "-o", hal],
                   env=dict(os.environ, GPU_MPC_OPT=str(opt)), check=True)
    manifest = json.loads(bindings.read_text())
    assert hashlib.sha256(hal.read_bytes()).hexdigest() == manifest["hal_sha256"]
    expected = {"input0": "P2"}
    if name != "ties":
        expected.update({f"fc{i}.{key}": "P1" for i in (1, 2) for key in ("weight", "bias")})
    assert {arg["name"]: arg["owner"] for arg in manifest["arguments"]} == expected
    return hal, bindings


def run(backend, hal, bindings, work, label, p2_inputs, profile=False):
    trace = work / f"{label}-{backend}"
    output = trace / "result.bin"
    trace.mkdir()
    command = [ROOT / "tests/mc/reference-run", hal, "--bindings", bindings, "--backend", backend,
               "--p1-inputs", work / "P1", "--p2-inputs", p2_inputs,
               "--trace-dir", trace, "--output", output]
    if profile:
        import shutil
        nsys = os.environ.get("NSYS") or shutil.which("nsys")
        if not nsys:
            raise RuntimeError("set NSYS for GPU profiling")
        prefix = trace / "activity"
        command = [nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                   "--output", prefix, *command]
    subprocess.run(command, check=True)
    messages, pids = [], []
    for rank in (1, 2, 3):
        lines = (trace / f"P{rank}.log").read_text().splitlines()
        header = re.fullmatch(fr"P{rank} pid=(\d+) " + (f"gpu={rank-1}" if backend == "gpu" else "cpu"), lines[0])
        assert header, lines[0]
        pids.append(int(header[1]))
        for line in lines[1:]:
            row = tuple(map(int, MSG.fullmatch(line).groups()))
            assert row[1] == rank
            messages.append(row)
    messages.sort()
    assert len(set(pids)) == 3 and len({m[0] for m in messages}) == len(messages)
    assert messages[-1][1:3] == (3, 2)
    opt = ROOT / "bazel-bin/src/pphlo_to_hal/native/gpu-mpc-opt"
    graph = subprocess.check_output([opt, hal, "--dump-aby3", "--bindings", bindings], text=True)
    (trace / "graph.txt").write_text(graph)
    declared = sorted(tuple(map(int, m)) for m in re.findall("send " + MSG.pattern, graph))
    assert messages == declared
    views = re.split(r"^P[123]$", graph, flags=re.M)[1:]
    assert [v.count("private_return") for v in views] == [0, 1, 0]
    owners = json.loads(bindings.read_text())["arguments"]
    for rank, view in enumerate(views, 1):
        owned = [arg["position"] for arg in owners if arg["owner"] == f"P{rank}"]
        assert list(map(int, re.findall(r"private_input arg=(\d+)", view))) == owned
    if profile:
        from aby3_gpu_trace import verify_activity
        subprocess.run([nsys, "export", "--type=sqlite", "--output", prefix.with_suffix(".sqlite"),
                        prefix.with_suffix(".nsys-rep")], check=True)
        import unittest
        verify_activity(unittest.TestCase(), prefix, messages, recipient_bytes=messages[-1][3],
                        party_pids=pids)
    print(f"{label} {backend}: {len(messages)} messages, {sum(m[3] for m in messages)} bytes", flush=True)
    return output, messages


def check_failed_party(hal, bindings, work):
    # P2 fails while the other ranks are waiting for its private input.
    # A prior result must survive, and the launcher must reap all workers.
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        folder = Path(tmp)
        output = folder / "result.bin"
        output.write_bytes(b"previous result")
        result = subprocess.run(
            [ROOT / "tests/mc/reference-run", hal, "--bindings", bindings, "--backend", "cpu",
             "--p1-inputs", work / "P1", "--p2-inputs", folder, "--output", output,
             "--trace-dir", folder, "--timeout", "30"],
            capture_output=True, text=True, timeout=40)
        assert result.returncode and "rank=1:" in result.stderr
        assert "timed out" not in result.stderr and output.read_bytes() == b"previous result"
        for path in folder.glob("P*.log"):
            pid = re.search(r"pid=(\d+)", path.read_text())
            if pid and Path("/proc").is_dir():
                assert not Path("/proc", pid[1]).exists(), f"surviving worker {pid[1]}"


def acceptance(work, gpu=False, profile=False, logits_only=False):
    for role in ("P1", "P2"):
        (work / role).mkdir()
    plain, fixed, bound, fixed_bound = examples(work)
    backends = ["cpu", "gpu"] if gpu else ["cpu"]
    cases = [("logits", ROOT / "src/first_example_logits.py")]
    if not logits_only:
        cases += [("digits", ROOT / "src/first_example.py"),
                  ("ties", ROOT / "tests/mc/programs/torch_argmax.py")]
    for label, source in cases:
        p2_inputs = work / "P2"
        if label == "ties":
            p2_inputs = work / "ties-P2"
            p2_inputs.mkdir()
            scores = np.full((128, 10), -2, dtype=np.float32)
            scores[0::4, [2, 7]] = 1
            scores[1::4, 9] = 1
            scores[2::4, [1, 4, 9]] = 0
            scores[3::4] = -1
            scores.tofile(p2_inputs / "input0.bin")
        hal, bindings = compile_model(source, work, label)
        if label == "logits":
            check_failed_party(hal, bindings, work)
        reference = None
        for backend in backends:
            output, messages = run(backend, hal, bindings, work, label, p2_inputs,
                                   profile and backend == "gpu")
            if reference is not None:
                assert reference == messages
            reference = messages
            if label == "logits":
                actual = np.fromfile(output, np.float32).reshape(128, 10).astype(np.float64)
                error = np.abs(actual - plain)
                assert np.all(error <= bound), (error.max(), bound)
                assert np.all(np.abs(np.rint(actual * SCALE).astype(np.int64) - fixed) <= fixed_bound)
                print(f"1280 logits: max abs error {error.max():.9g}, max bound {bound.max():.9g}", flush=True)
            else:
                expected = plain.argmax(1) if label == "digits" else scores.argmax(1)
                np.testing.assert_array_equal(np.fromfile(output, np.int64), expected)
                print(f"128 {label} match", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--logits-only", action="store_true")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "build/aby3-mlp")
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run-", dir=args.artifacts))
    print(work, flush=True)
    acceptance(work, args.gpu or args.profile, args.profile, args.logits_only)
