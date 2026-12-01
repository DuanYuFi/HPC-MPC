import importlib.util
import unittest
from functools import partial

import numpy as np
import spu
from spu.utils.distributed import SPU
from spu.utils import frontend
from spu.utils.simulation import Simulator, sim_jax

from .compiler import compile_device


class JaxParityTest(unittest.TestCase):
    def test_same_bytes_as_spu_runtime(self):
        def multiply_add(x, y):
            return x * y + x

        x = np.arange(3, dtype=np.int32)
        y = np.array([3, 4, 5], dtype=np.int32)
        simulator = Simulator.simple(3, spu.ProtocolKind.ABY3, spu.FieldType.FM64)
        native = sim_jax(simulator, multiply_add)
        np.testing.assert_array_equal(native(x, y), x * y + x)

        device = partial(compile_device, framework="jax")
        placed_x = device("P1")(lambda: x)()
        placed_y = device("P2")(lambda: y)()
        compiled = device("SPU")(multiply_add)(placed_x, placed_y)
        self.assertEqual(compiled.code, native.pphlo.encode())

    def test_public_value_static_argument_and_options(self):
        def compute(x, axis, *, bias):
            return (x + bias).sum(axis)

        options = spu.CompilerOptions()
        options.disable_reduce_truncation_optimization = True
        x = np.zeros((3, 4), dtype=np.float32)
        bias = np.ones(4, dtype=np.float32)
        device = partial(compile_device, framework="jax")
        secret = device("P1")(lambda: x)()
        compiled = device("SPU")(compute, static_argnums=(1,), copts=options)(secret, 1, bias=bias)

        reference, _ = frontend.compile(
            frontend.Kind.JAX, compute, (x, 1), {"bias": bias}, ["x", "bias"],
            [spu.Visibility.VIS_SECRET, spu.Visibility.VIS_PUBLIC],
            lambda _: ["out"], static_argnums=(1,), copts=options,
        )
        self.assertEqual(compiled.code, reference.code)


@unittest.skipUnless(importlib.util.find_spec("torch_xla"), "requires native Linux PyTorch/XLA")
class TorchParityTest(unittest.TestCase):
    def test_mnist_against_native_frontend(self):
        import torch
        from first_example import model, program, sample_batch

        images = sample_batch()
        traced = torch.export.export(model, (images,))
        private = SPU.Object(None, (), images.shape, np.dtype("float32"), spu.Visibility.VIS_SECRET)
        for public_weights in (False, True):
            with self.subTest(public_weights=public_weights):
                if public_weights:
                    placed = compile_device("P2")(sample_batch)()
                    compiled = compile_device("SPU")(model)(model.state_dict(), placed)
                    state = model.state_dict()
                else:
                    compiled = program(compile_device)
                    state = dict.fromkeys(model.state_dict(), private)
                reference, _, _ = frontend.torch_compile(
                    traced, [private], [images], state, spu.CompilerOptions()
                )
                self.assertEqual(compiled.code, reference.code)
                self.assertIn(b"pphlo.", compiled.code)
