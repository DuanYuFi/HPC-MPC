import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import spu
from jax._src.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir
from spu.utils.simulation import Simulator

from programs import matrix_product, positive_sum, vector_arithmetic


MC = Path(__file__).resolve().parents[2] / "src/mc"


class CompilerTest(unittest.TestCase):
    def check_program(self, task, inputs, expected, hal_ops, *, atol=0):
        with tempfile.TemporaryDirectory() as tmp:
            pphlo = Path(tmp) / "model.pphlo.mlir"
            hal = Path(tmp) / "model.hal.mlir"
            for args in (["--emit", "pphlo", "-o", pphlo], ["--emit", "hal", "-o", hal]):
                cmd = [MC, task.__file__, *args]
                proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=120)
                self.assertEqual(proc.returncode, 0, f"{cmd}\n{proc.stdout}{proc.stderr}")

            executable = spu.ExecutableProto(
                name=task.__name__, code=pphlo.read_bytes(),
                input_names=[f"in{i}" for i in range(len(inputs))], output_names=["out"],
            )
            simulate = Simulator.simple(3, spu.ProtocolKind.ABY3, spu.FieldType.FM64)
            actual, = simulate(executable, *inputs)
            self.assertEqual(actual.shape, expected.shape)
            self.assertEqual(actual.dtype, expected.dtype)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)

            root = MC.parents[1]
            runner = Path(os.environ.get("SPU_HAL_CHECK", root / "bazel-bin/src/pphlo_to_hal/hal_reference/check"))
            if runner.is_file():
                for i, value in enumerate(inputs):
                    np.asarray(value).tofile(Path(tmp) / f"in{i}.bin")
                expected.tofile(Path(tmp) / "out0.bin")
                for profile in ("minimal", "aby3"):
                    config = root / "src/pphlo_to_hal/protocols" / f"{profile}.json"
                    output = Path(tmp) / f"{profile}.hal.mlir"
                    subprocess.run([MC, pphlo, "--emit", "hal", "--protocol", config, "-o", output], check=True)
                    subprocess.run([runner, pphlo, output, "--protocol", config, "--inputs", tmp,
                                    "--atol", str(atol)], check=True, timeout=120)

            with make_ir_context() as ctx:
                ctx.allow_unregistered_dialects = True
                module = ir.Module.parse(hal.read_text())
                main, = module.body.operations
                operations = {op.operation.name for op in main.body.blocks[0].operations}
                self.assertTrue(set(hal_ops) <= operations, f"missing {set(hal_ops) - operations}")
                result, = main.type.results
                tensor = ir.RankedTensorType(result)
                self.assertEqual(tuple(tensor.shape), expected.shape)
                self.assertEqual(str(tensor.encoding), "#hal.A")
                self.assertEqual(str(tensor.element_type), {"f": "f32", "i": "i32"}[expected.dtype.kind])


class JaxPrograms(CompilerTest):
    def test_vector_arithmetic(self):
        task = vector_arithmetic
        self.check_program(task, [task.X, task.Y], task.X * task.Y + task.X,
                           ["hal.mul_aa", "hal.add_aa"])

    def test_positive_sum(self):
        task = positive_sum
        self.check_program(task, [task.X], np.array([3, 6], dtype=np.int32),
                           ["hal.msb_a2b", "hal.add_aa"])

    def test_matrix_product(self):
        task = matrix_product
        self.check_program(task, [task.X, task.Y], task.X @ task.Y,
                           ["hal.matmul_aa", "hal.trunc_a"], atol=2 ** -18)


class TorchPrograms(CompilerTest):
    def test_first_example_aby3(self):
        from aby3_acceptance import build_tools
        from aby3_mlp import acceptance
        from aby3_ops import OPS, check

        trace_root = os.environ.get("ABY3_GPU_TRACE_DIR")
        build_tools(with_gpu=bool(trace_root), workers=True)
        for kernel in OPS:
            with self.subTest(kernel=kernel):
                check(kernel, gpu=bool(trace_root))
        if trace_root:
            parent = Path(trace_root).resolve()
            parent.mkdir(parents=True, exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix="mlp-", dir=parent))
            print(f"Three-party traces: {work}", flush=True)
            acceptance(work, gpu=True, profile=True)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                acceptance(Path(tmp))

    def test_secret_matmul_aby3(self):
        from aby3_acceptance import run_acceptance

        run_acceptance(self)

    def check_model(self, task, hal_ops, *, atol=1e-4):
        import torch
        from spu.utils.frontend import torch_compile

        model, x = task.model, task.sample()
        with torch.no_grad():
            expected = model(x).numpy()
        # XLA can reorder parameters and inputs. Ask the native SPU frontend
        # for the flattened buffers, then execute the PPHLO emitted by mc.
        exported = torch.export.export(model, (x,))
        _, _, buffers = torch_compile(exported, [x], [x], model.state_dict(), spu.CompilerOptions())
        inputs = [np.asarray(value) for value in buffers]
        self.check_program(task, inputs, expected, hal_ops, atol=atol)

    def test_mlp(self):
        from programs import torch_mlp

        self.check_model(torch_mlp, ["hal.matmul_aa", "hal.msb_a2b"])

    def test_cnn(self):
        from programs import torch_cnn

        self.check_model(torch_cnn, ["hal.matmul_aa", "hal.trunc_a"])

    def test_transformer(self):
        from programs import torch_transformer

        self.check_model(torch_transformer, ["hal.matmul_aa", "hal.trunc_a"], atol=0.01)


if __name__ == "__main__":
    unittest.main()
