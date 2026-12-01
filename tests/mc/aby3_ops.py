"""One actual HAL kernel on three replicated shares; CPU is the GPU oracle."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "bazel-bin/tests/mc"
OPT = ROOT / "bazel-bin/src/pphlo_to_hal/native/gpu-mpc-opt"
OPS = dict(msb_a2b=("A", "B"), mul_a1b=("AB", "A"), b2a=("B", "A"),
           mul_aa=("AA", "A"), equal_aa=("AA", "B"), a2b=("A", "B"),
           b2a_word=("B", "A"), and_bb=("BB", "B"), xor_bb=("BB", "B"),
           and_bp=("BP", "B"), xor_bp=("BP", "B"), lshift_b=("BP", "B"),
           rshift_b=("BP", "B"))


def check(op, gpu=False):
    inputs, result = OPS[op]
    x = np.array([0, 1, -1, -(1 << 63), (1 << 63) - 1, -17, 33, -5], np.int64).view(np.uint64)
    y = np.array([0, -1, 1, -(1 << 63), -5, -17, 0, 7], np.int64).view(np.uint64)
    bit = np.array([0, 1, 0, 1, 0, 1, 1, 0], np.uint64)
    narrow = op in ("b2a", "msb_a2b", "mul_a1b", "equal_aa")
    shifts = np.array([0, 63, 0, 63, 1, 31, 32, 17], dtype=np.uint64)
    rhs = shifts if op in ("lshift_b", "rshift_b") else y
    arrays = [bit if rep == "B" and narrow else [x, rhs][i] for i, rep in enumerate(inputs)]
    expected = dict(msb_a2b=x >> 63, mul_a1b=x * bit, b2a=bit, mul_aa=x * y,
                    equal_aa=x == y, a2b=x, b2a_word=x, and_bb=x & y, and_bp=x & y,
                    xor_bb=x ^ y, xor_bp=x ^ y, lshift_b=x << shifts, rshift_b=x >> shifts)[op]
    def typ(rep):
        width = 1 if narrow and (rep == "B" or op == "b2a") else 64
        encoding = "" if rep == "P" else f", #hal.{rep}"
        return f"tensor<8xi{width}{encoding}>"
    args = [f"%x{i}" for i in range(len(inputs))]
    types = [typ(rep) for rep in inputs]
    private = [i for i, rep in enumerate(inputs) if rep != "P"]
    signature = ", ".join(f"{args[i]}: {types[i]}" for i in private)
    literal = (f'%x1 = "hal.constant"() <{{value = dense<{rhs.view(np.int64).tolist()}> : {typ("P")}}}>'
               f' : () -> {typ("P")}\n' if "P" in inputs else "")
    kernel = "b2a" if op == "b2a_word" else op
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        hal = work / "op.hal"
        hal.write_text('module attributes {hal.protocol = "aby3", hal.target = "FM64/fxp18", hal.version = 2 : i64} {\n'
                       f'func.func @main({signature}) -> {typ(result)} {{\n{literal}'
                       f'%r = "hal.{kernel}"({", ".join(args)}) : ({", ".join(types)}) -> {typ(result)}\n'
                       f'return %r : {typ(result)}\n}}\n}}\n')
        if op in ("a2b", "b2a", "b2a_word", "and_bb", "xor_bb", "and_bp", "xor_bp", "lshift_b", "rshift_b"):
            # Run SPU's ABY3 HAL reference on the same logical operands. PPHLO
            # expresses a share conversion as the identity on its secret value.
            t = f'tensor<8x!pphlo.secret<i{1 if op == "b2a" else 64}>>'
            declarations = ", ".join(f"{args[i]}: {t}" for i in private)
            body = []
            if "P" in inputs:
                body.append(f"%x1 = pphlo.constant dense<{rhs.view(np.int64).tolist()}> : {typ('P')}")
            value = "%x0"
            if len(inputs) == 2:
                operation = {"and_bb": "and", "and_bp": "and", "xor_bb": "xor", "xor_bp": "xor",
                             "lshift_b": "shift_left", "rshift_b": "shift_right_logical"}[op]
                right = typ("P") if "P" in inputs else t
                body.append(f'%r = "pphlo.{operation}"(%x0, %x1) : ({t}, {right}) -> {t}')
                value = "%r"
            pp = work / "ref.pphlo.mlir"
            pp.write_text(f'func.func @main({declarations}) -> {t} {{\n' +
                          "\n".join(body) + f'\nreturn {value} : {t}\n}}')
            dtype = np.bool_ if op == "b2a" else np.uint64
            for i in private:
                arrays[i].astype(dtype).tofile(work / f"in{i}.bin")
            expected.astype(dtype).tofile(work / "out0.bin")
            check_bin = os.environ.get("SPU_HAL_CHECK", ROOT / "bazel-bin/src/pphlo_to_hal/hal_reference/check")
            subprocess.run([check_bin, pp, hal, "--inputs", work], check=True)
        graph = subprocess.check_output([OPT, hal, "--dump-aby3"], text=True)
        pattern = r"msg=(\d+) P(\d)->P(\d) bytes=(\d+)"
        declared = sorted(re.findall("send " + pattern, graph))
        assert declared == sorted(re.findall("recv " + pattern, graph))
        for seed in (12, 997, 2008):
            seed_dir = work / str(seed)
            seed_dir.mkdir()
            rng = np.random.default_rng(seed)
            for i in private:
                value, rep = arrays[i], inputs[i]
                a, b = rng.bit_generator.random_raw((2, 8))
                parts = [a, b, value - a - b if rep == "A" else value ^ a ^ b]
                for p in range(3):
                    for slot in (0, 1):
                        parts[(p + slot) % 3].tofile(seed_dir / f"P{p+1}.arg{i}.{slot}.bin")
            oracle = None
            for backend in (("cpu", "gpu") if gpu else ("cpu",)):
                directory = seed_dir / backend
                directory.mkdir()
                for source in seed_dir.glob("P*.arg*.bin"):
                    (directory / source.name).hardlink_to(source)
                trace = subprocess.check_output([BIN / f"aby3_{backend}_fixture", hal, directory], text=True)
                assert sorted(re.findall(pattern, trace)) == declared
                parts = [[np.fromfile(directory / f"P{p+1}.out0.{s}.bin", np.uint64) for s in (0, 1)] for p in range(3)]
                for p in range(3):
                    np.testing.assert_array_equal(parts[p][1], parts[(p + 1) % 3][0])
                a, b, c = [pair[0] for pair in parts]
                np.testing.assert_array_equal(a + b + c if result == "A" else a ^ b ^ c, expected)
                if oracle is None:
                    oracle = (parts, trace)
                else:
                    np.testing.assert_array_equal(parts, oracle[0])
                    assert trace == oracle[1]
    print(f"{op}: 3 random sharings, {len(declared)} messages, {'CPU/GPU' if gpu else 'CPU'} passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=OPS)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    check(args.op, args.gpu)
