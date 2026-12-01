"""Full-size HAL-to-ABY3 acceptance checks. All reconstruction is test-side."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import NamedTuple

import numpy as np
from jax._src.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir

from programs import torch_secret_matmul

ROOT = Path(__file__).resolve().parents[2]
MC = ROOT / "src/mc"
SCALE = 1 << 18


class Tools(NamedTuple):
    compiler: Path
    cpu: Path
    gpu: Path | None


def build_tools(with_gpu, *, workers=False):
    bundled = ROOT / "build/bazel-6.5.0/bin/bazel"
    bazel = [bundled if bundled.exists() else "bazel"]
    cache = os.environ.get("BAZEL_OUTPUT_USER_ROOT", ROOT / "build/bazel-cache")
    if Path(cache).is_dir():
        bazel.append(f"--output_user_root={cache}")
    env = dict(os.environ, PYTHON_BIN_PATH=sys.executable,
               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    options = []
    targets = ["//:gpu-mpc-opt", "//tests/mc:aby3_cpu_fixture"]
    if workers:
        targets.append("//src/protocols/aby3:cpu_worker")
    if with_gpu:
        if workers:
            targets.append("//src/protocols/aby3:gpu_worker")
        archs = os.environ.get("ABY3_CUDA_ARCHS", "sm_80")
        options = ["--@rules_cuda//cuda:enable=true", f"--@rules_cuda//cuda:archs={archs}"]
        targets.append("//tests/mc:aby3_gpu_fixture")
    subprocess.run([*bazel, "build", *options, *targets], cwd=ROOT, env=env, check=True)
    return Tools(ROOT / "bazel-bin/src/pphlo_to_hal/native/gpu-mpc-opt",
                 ROOT / "bazel-bin/tests/mc/aby3_cpu_fixture",
                 ROOT / "bazel-bin/tests/mc/aby3_gpu_fixture" if with_gpu else None)


def write_argument(directory, index, parts):
    for p in range(3):
        for slot in range(2):
            parts[(p + slot) % 3].tofile(directory / f"P{p+1}.arg{index}.{slot}.bin")


def reconstruct(directory, name, shape):
    def read(p, slot):
        return np.fromfile(directory / f"P{p+1}.{name}.{slot}.bin", np.uint64).reshape(shape)

    parts = [read(p, 0) for p in range(3)]
    for p in range(3):
        np.testing.assert_array_equal(read(p, 1), parts[(p + 1) % 3])
    return (parts[0] + parts[1] + parts[2]).view(np.int64)


def verify_ir(test, compiler, pphlo, hal, x, w):
    # XLA can reorder inputs. The two shapes uniquely identify their bindings
    # in BOTH full-size cases (including the square activation of fc2).
    with make_ir_context() as ctx:
        ctx.allow_unregistered_dialects = True
        generic = subprocess.check_output([compiler, "--print-pphlo", pphlo], text=True)
        pmodule = ir.Module.parse(generic)
        pfunc, = pmodule.body.operations
        test.assertEqual(len(pfunc.type.inputs), 2)
        for typ in [*pfunc.type.inputs, *pfunc.type.results]:
            test.assertEqual(str(ir.RankedTensorType(typ).element_type), "!pphlo.secret<f32>")
        module = ir.Module.parse(hal.read_text())
        func, = module.body.operations
        args = [ir.RankedTensorType(t) for t in func.type.inputs]
        test.assertEqual([tuple(t.shape) for t in args],
                         [tuple(ir.RankedTensorType(t).shape) for t in pfunc.type.inputs])
        test.assertCountEqual([tuple(t.shape) for t in args], [x.shape, w.shape])
        for t in [*args, ir.RankedTensorType(func.type.results[0])]:
            test.assertEqual(str(t.encoding), "#hal.A")
            test.assertEqual(str(t.element_type), "f32")
        block = func.body.blocks[0]
        dot, trunc, ret = [op.operation for op in block.operations]
        test.assertEqual([dot.name, trunc.name, ret.name],
                         ["hal.matmul_aa", "hal.trunc_a", "func.return"])
        test.assertEqual(tuple(ir.RankedTensorType(dot.operands[0].type).shape), x.shape)
        test.assertEqual(tuple(ir.RankedTensorType(dot.operands[1].type).shape), w.shape)
        test.assertEqual(str(ir.RankedTensorType(dot.results[0].type).element_type), "i64")
        test.assertEqual(trunc.operands[0], dot.results[0])
        test.assertEqual(ret.operands[0], trunc.results[0])
        test.assertEqual(ir.IntegerAttr(trunc.attributes["bits"]).value, 18)
        return [x if tuple(t.shape) == x.shape else w for t in args]


def verify_trace(test, compiler, hal, trace, output_bytes):
    def dump(*args):
        return subprocess.check_output([compiler, hal, "--dump-aby3", *args], text=True)

    views = [dump(f"--party=P{p}") for p in (1, 2, 3)]
    test.assertEqual("".join(views), dump())
    message = r"msg=(\d+) P(\d)->P(\d) bytes=(\d+)"
    actual = [tuple(map(int, re.fullmatch(message, line).groups()))
              for line in trace.splitlines()]
    edges = [(1, 3), (2, 1), (3, 2),  # multiplication
             (3, 1), (3, 1),           # additive correction shares
             (2, 1), (1, 2),           # masked opening
             (2, 1), (1, 2)]           # replicated output
    test.assertEqual([(a, b, n) for _, a, b, n in actual],
                     [(a, b, output_bytes) for a, b in edges])
    test.assertEqual(len({msg for msg, *_ in actual}), len(edges))
    parents = {}
    for party, view in enumerate(views, start=1):
        for action, endpoint in (("send", 1), ("recv", 2)):
            records = [tuple(map(int, match)) for match in re.findall(action + " " + message, view)]
            test.assertEqual(records, [row for row in actual if row[endpoint] == party])
        for node, deps in re.findall(r"^  n(\d+) .* deps=\[([^\]]*)\]$", view, re.M):
            parents[int(node)] = [int(dep[1:]) for dep in deps.split(",") if dep]
    def ancestors(node):
        upstream = set()
        for dep in parents[node]:
            upstream.add(dep)
            upstream.update(ancestors(dep))
        return upstream

    ids = [row[0] for row in actual]
    test.assertIn(ids[2], ancestors(ids[5]))
    test.assertIn(ids[1], ancestors(ids[6]))
    test.assertIn(ids[6], ancestors(ids[7]))
    test.assertTrue({ids[3], ids[4], ids[5]} <= ancestors(ids[8]))
    for correction in ids[3:5]:
        test.assertTrue(set(ids[:3]).isdisjoint(ancestors(correction)))
    return actual


def run_fixtures(test, tools, hal, directory, outputs, *, profile=None, repeat=False):
    args = ["--repeat"] if repeat else []
    cpu_trace = subprocess.check_output([tools.cpu, hal, directory, *args], text=True)
    if not tools.gpu:
        return directory, cpu_trace

    # Each runner must produce every output itself. Link only the input files.
    gpu_dir = directory / "gpu"
    gpu_dir.mkdir()
    for source in directory.glob("P*.arg*.bin"):
        (gpu_dir / source.name).hardlink_to(source)
    if profile is not None:
        from aby3_gpu_trace import profile_fixture
        trace = profile_fixture(tools.gpu, hal, gpu_dir, profile)
    else:
        trace = subprocess.check_output([tools.gpu, hal, gpu_dir, *args], text=True)
    test.assertEqual(trace.splitlines(), cpu_trace.splitlines())
    for name in outputs:
        for party in (1, 2, 3):
            for slot in (0, 1):
                filename = f"P{party}.{name}.{slot}.bin"
                test.assertTrue((gpu_dir / filename).read_bytes() == (directory / filename).read_bytes(),
                                f"CPU and GPU shares differ for {filename}")
    return gpu_dir, trace


def check_layer(test, tools, directory, layer, profile=None):
    import torch

    compiler = tools.compiler
    model, inputs = torch_secret_matmul.example(layer)
    with torch.no_grad():
        plain = model(inputs).numpy()
        x, w = inputs.numpy(), model.weight.numpy()
    k, n = {"fc1": (784, 128), "fc2": (128, 10)}[layer]
    test.assertEqual((x.shape, w.shape, plain.shape), ((128, k), (k, n), (128, n)))
    pphlo, hal = directory / "dot.pphlo.mlir", directory / "dot.hal.mlir"
    env = dict(os.environ, ABY3_TEST_LAYER=layer, GPU_MPC_OPT=str(compiler))
    subprocess.run([MC, "--emit", "pphlo", torch_secret_matmul.__file__, "-o", pphlo],
                   env=env, check=True)
    subprocess.run([MC, pphlo, "--emit", "hal", "--protocol", ROOT / "src/pphlo_to_hal/protocols/aby3.json",
                    "-o", hal], env=env, check=True)
    buffers = verify_ir(test, compiler, pphlo, hal, x, w)
    rng = np.random.default_rng(711)
    for arg, value in enumerate(buffers):
        encoded = (value * SCALE).astype(np.int64).view(np.uint64)
        a, b = rng.bit_generator.random_raw((2, *value.shape))
        write_argument(directory, arg, [a, b, encoded - a - b])
    output_dir, trace = run_fixtures(test, tools, hal, directory, ["product0", "out0"], profile=profile)
    messages = verify_trace(test, compiler, hal, trace, plain.size * 8)
    if profile is not None:
        from aby3_gpu_trace import verify_activity
        verify_activity(test, profile, messages)
    # These fixtures bound every dot by 784*16^2 / 2^20. Both the wide
    # integer oracle and PyTorch float32 accumulation are exact here.
    raw = (x * SCALE).astype(np.int64) @ (w * SCALE).astype(np.int64)
    np.testing.assert_array_equal(raw, reconstruct(output_dir, "product0", plain.shape))
    np.testing.assert_array_equal(raw, plain.astype(np.float64) * SCALE**2)
    test.assertTrue(np.any(raw % SCALE))
    result = reconstruct(output_dir, "out0", plain.shape)
    error = result - raw // SCALE
    test.assertTrue(np.all((error == 0) | ((error == 1) & (raw % SCALE != 0))),
                    f"{layer}: unexpected encoded truncation errors {np.unique(error)}")
    print(f"{layer}: {plain.size} outputs, {len(trace.splitlines())} messages, "
          f"{sum(m[3] for m in messages)} bytes, truncation errors "
          f"0: {np.count_nonzero(error == 0)}, 1: {np.count_nonzero(error == 1)}")


def small_ring_oracle(test):
    # Enumerate the reconstructed TruncPrSp formula independently of graph
    # execution. Integer counts verify exact stochastic rounding probabilities.
    k = 6
    ring = 1 << k
    bias = ring // 4

    def trunc(x, r, m):
        c = (x + bias + r) % ring
        unit = 1 << (k - 1 - m)
        middle = lambda v: (v >> m) % unit
        bit = (r ^ c) >> (k - 1)
        return middle(c) - middle(r) + bit * unit - (bias >> m)

    for x in range(-bias, bias):
        for m in range(1, k):
            if m == k - 1:
                values = [trunc(trunc(x, r, k - 2), s, 1)
                          for r in range(ring) for s in range(ring)]
            else:
                values = [trunc(x, r, m) for r in range(ring)]
            floor, rem = divmod(x, 1 << m)
            test.assertTrue(all(y in (floor, floor + bool(rem)) for y in values))
            test.assertEqual(values.count(floor + 1) * (1 << m), rem * len(values))


def check_truncation(test, tools, directory):
    shifts = [18, 1, 8, 32, 62, 63]
    # First five pairs reproduce both signed wraps in the old Fig. 2 fixture.
    u = [SCALE - 1, 0, -SCALE - 1, 2**63 - 1, -2**63]
    v = [1, SCALE + 31, 0, 2**63 - 1, -2**63]
    limit = 1 << 62
    inputs = sorted({n for m in shifts for sign in (-1, 0, 1) for d in (-1, 0, 1)
                     if -limit <= (n := sign * (1 << m) + d) < limit}
                    | {-limit, -limit + 1, limit - 2, limit - 1})
    u = np.array(u + inputs, dtype=np.int64).view(np.uint64)
    v = np.array(v + [0] * len(inputs), dtype=np.int64).view(np.uint64)
    x = (u + v).view(np.int64).tolist()
    split = np.random.default_rng(12).bit_generator.random_raw(v.shape)
    write_argument(directory, 0, [u, split, v - split])
    t = f"tensor<{len(x)}xi64, #hal.A>"
    outputs = [f"%y{i}" for i in range(len(shifts))]
    lines = ['module attributes {hal.protocol = "aby3", hal.target = "FM64/fxp18", '
             'hal.version = 2 : i64} {', f'func.func @main(%x: {t}) -> '
             f'({", ".join([t] * len(shifts))}) {{']
    for i, m in enumerate(shifts):
        positive = "true" if i % 2 else "false"
        lines.append(f'{outputs[i]} = "hal.trunc_a"(%x) {{bits = {m} : i64, '
                     f'positive = {positive}}} : ({t}) -> {t}')
    lines.append(f'return {", ".join(outputs)} : {", ".join([t] * len(shifts))}')
    hal = directory / "trunc.hal.mlir"
    hal.write_text("\n".join([*lines, "}", "}", ""]))
    names = [f"{prefix}{i}" for prefix in ("out", "repeat") for i in range(len(shifts))]
    output_dir, trace = run_fixtures(test, tools, hal, directory, names, repeat=True)
    edges = []
    for i in range(len(shifts) + 1):  # m=63 expands into two independent draws
        a, b, h = [1 + (i + j) % 3 for j in range(3)]
        edges.extend([(h, a), (h, a), (b, a), (a, b), (b, a), (a, b)])
    test.assertEqual(re.findall(r"P(\d)->P(\d) bytes=(\d+)", trace),
                     [(str(a), str(b), str(u.nbytes)) for a, b in edges])
    # Each draw occupies a disjoint AES interval, shared by its two endpoints.
    intervals = {}
    for rank in (1, 2, 3):
        view = subprocess.check_output([tools.compiler, hal, "--dump-aby3", f"--party=P{rank}"],
                                       text=True)
        for peer, start in re.findall(r"pair_random peer=P(\d) block=(\d+)", view):
            intervals.setdefault(int(start), []).append((rank, int(peer)))
    blocks = (u.size + 1) // 2
    draws = 6 * (len(shifts) + 1)
    test.assertEqual(sorted(intervals), list(range(0, draws * blocks, blocks)))
    for pair in intervals.values():
        test.assertEqual(len(pair), 2)
        test.assertEqual(pair[0], pair[1][::-1])
    for i, m in enumerate(shifts):
        for prefix in ("out", "repeat"):
            y = reconstruct(output_dir, f"{prefix}{i}", u.shape)
            for n, actual in zip(x, y.tolist()):
                test.assertIn(actual, (n // (1 << m), -(-n // (1 << m))))
        test.assertNotEqual((output_dir / f"P1.out{i}.0.bin").read_bytes(),
                            (output_dir / f"P1.repeat{i}.0.bin").read_bytes())


def run_acceptance(test):
    profile_root = os.environ.get("ABY3_GPU_TRACE_DIR")
    trace_dir = None
    if profile_root:
        parent = Path(profile_root).resolve()
        parent.mkdir(parents=True, exist_ok=True)
        trace_dir = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
        print(f"Nsight traces: {trace_dir}", flush=True)
    tools = build_tools(with_gpu=trace_dir is not None)
    for layer in ("fc1", "fc2"):
        with test.subTest(layer=layer), tempfile.TemporaryDirectory() as tmp:
            check_layer(test, tools, Path(tmp), layer, trace_dir / layer if trace_dir else None)
    small_ring_oracle(test)
    with test.subTest(case="TruncPrSp boundaries"), tempfile.TemporaryDirectory() as tmp:
        check_truncation(test, tools, Path(tmp))
