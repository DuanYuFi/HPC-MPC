import json
from pathlib import Path
import tempfile
import unittest

from .compiler import compile_generic, native_bytes, verify_module


ROOT = Path(__file__).parent
A = 'tensor<2x2x!pphlo.secret<f32>>'
DOT = f'''func.func @main(%x: {A}, %y: {A}) -> {A} {{
  %v = pphlo.dot %x, %y : ({A}, {A}) -> {A}
  return %v : {A}
}}'''


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.profile = Path(tmp.name) / 'target.json'
        self.minimal = json.loads((ROOT / 'protocols/minimal.json').read_text())
        self.kernel = dict(kernel='fixed_dot', semantic='pphlo.dot', inputs='AA', outputs='B',
                           dtypes=['f32', 'f32'], shapes=[[2, -1], [-1, 2]])

    def write(self, *capabilities):
        self.profile.write_text(json.dumps({**self.minimal, 'kernels': self.minimal['kernels'] + list(capabilities)}))
        return self.profile

    def test_vector_composites(self):
        source = (ROOT / 'native/tests/composites.pphlo').read_bytes()
        exposed = native_bytes(source, None, '--annotate-inputs')
        self.assertIn(b'@gpu_mpc.one_hot', exposed)
        self.assertIn(b'@gpu_mpc.gelu_tanh', exposed)
        self.assertNotIn(b'pphlo.tanh ', exposed)
        changed = native_bytes(source.replace(b'0.044715', b'0.04'), None, '--annotate-inputs')
        self.assertNotIn(b'@gpu_mpc.gelu_tanh', changed)

        def kernel(name, output):
            return dict(kernel=name, semantic='pphlo.custom_call:gpu_mpc.' + name,
                        inputs='A', outputs=output, shapes=[[6]])

        hot, gelu = kernel('one_hot', 'B'), kernel('gelu_tanh', 'A')
        direct = compile_generic(exposed, self.write(hot, gelu))
        calls = [line for line in direct.splitlines() if '"hal.protocol_call"' in line]
        self.assertEqual(len(calls), 2)
        self.assertIn('(tensor<6xi32, #hal.A>) -> tensor<24xi1, #hal.B>', calls[0])
        self.assertIn('(tensor<6xf32, #hal.A>) -> tensor<6xf32, #hal.A>', calls[1])
        # Even an unconstrained vendor declaration must respect the HAL vector ABI.
        unconstrained = {k: v for k, v in gelu.items() if k != 'shapes'}
        with self.assertRaisesRegex(ValueError, 'flat vectors'):
            verify_module(direct.replace('6xf32, #hal.A', '2x3xf32, #hal.A'),
                          self.write(hot, unconstrained))
        with self.assertRaisesRegex(ValueError, 'invalid one_hot'):
            compile_generic(exposed.replace(b'depth = 4', b'depth = 5'))
        mixed = compile_generic(exposed, self.write(hot, {**gelu, 'shapes': [[2, 3]]}))
        self.assertEqual(mixed.count('"hal.protocol_call"'), 1)
        self.assertIn('"hal.trunc_a"', mixed)
        self.assertIn('"hal.gelu_a"', compile_generic(exposed))
        fallback = compile_generic(exposed, self.write())
        self.assertNotIn('"hal.protocol_call"', fallback)
        self.assertIn('"hal.iota"', fallback)
        self.assertIn('"hal.trunc_a"', fallback)

    def test_private_embedding_uses_unscaled_arithmetic_selector(self):
        ids = 'tensor<2x3x!pphlo.secret<i32>>'
        hot = 'tensor<2x3x5x!pphlo.secret<i1>>'
        flat = 'tensor<6x5x!pphlo.secret<i1>>'
        weights = 'tensor<5x4x!pphlo.secret<f32>>'
        matrix = 'tensor<6x4x!pphlo.secret<f32>>'
        result = 'tensor<2x3x4x!pphlo.secret<f32>>'
        source = f"""func.func @main(%ids: {ids}, %weights: {weights}) -> {result} {{
          %h = pphlo.custom_call @gpu_mpc.one_hot(%ids) {{depth = 5 : i64}} : ({ids}) -> {hot}
          pphlo.free %ids : {ids}
          %flat = pphlo.reshape %h : ({hot}) -> {flat}
          %dot = pphlo.dot %flat, %weights : ({flat}, {weights}) -> {matrix}
          %restore = pphlo.reshape %dot : ({matrix}) -> {result}
          return %restore : {result}
        }}""".encode()
        exposed = native_bytes(source, None, '--annotate-inputs')
        self.assertEqual(exposed.count(b'@gpu_mpc.embedding'), 1)
        self.assertNotIn(b'@gpu_mpc.one_hot', exposed)
        self.assertNotIn(b'pphlo.dot ', exposed)
        self.assertLess(exposed.index(b'@gpu_mpc.embedding'), exposed.index(b'pphlo.free'))
        hal = compile_generic(exposed)
        self.assertEqual(hal.count('"hal.one_hot_a"'), 1)
        self.assertEqual(hal.count('"hal.matmul_aa"'), 1)
        self.assertIn('tensor<6x5xi1, #hal.A>', hal)
        self.assertNotIn('"hal.trunc_a"', hal)
        self.assertNotIn('"hal.b2a"', hal)
        graph = native_bytes(hal.encode(), None, '--dump-aby3')
        self.assertIn(b' matmul shape=[6,4]', graph)
        with self.assertRaisesRegex(ValueError, 'invalid arithmetic one-hot'):
            verify_module(hal.replace('depth = 5', 'depth = 6'))
        with self.assertRaisesRegex(ValueError, 'invalid arithmetic one-hot'):
            verify_module(hal.replace('6x5xi1', '6x5xi64'))
        minimal = compile_generic(exposed, self.write())
        self.assertNotIn('"hal.one_hot_a"', minimal)
        self.assertIn('"hal.mul_aa"', minimal)
        # The same physical number of elements does not permit swapping token axes.
        reshaped = source.replace(result.encode(), b'tensor<3x2x4x!pphlo.secret<f32>>')
        self.assertNotIn(b'@gpu_mpc.embedding', native_bytes(reshaped, None, '--annotate-inputs'))

    def test_direct_fixed_dot_and_fallback(self):
        code = compile_generic(DOT, self.write(self.kernel))
        self.assertIn('kernel = "fixed_dot"', code)
        self.assertIn('signature = "AA->B"', code)
        self.assertNotIn('hal.trunc_a', code)
        verify_module(code, self.profile)
        for condition in [dict(shapes=[[3, 2], [2, 2]]), dict(attrs={'algorithm': '"other"'}),
                          dict(inputs='BA'), dict(outputs='P')]:
            with self.subTest(condition=condition):
                code = compile_generic(DOT, self.write({**self.kernel, **condition}))
                self.assertNotIn('hal.protocol_call', code)
                self.assertIn('hal.mul_aa', code)
                self.assertEqual(code.count('"hal.trunc_a"'), 1)

    def test_binary_selector_dot_uses_matrix_kernel(self):
        selector = 'tensor<2x7x!pphlo.secret<i1>>'
        weights = 'tensor<7x3x!pphlo.secret<f32>>'
        out = 'tensor<2x3x!pphlo.secret<f32>>'
        source = f"""func.func @main(%s: {selector}, %w: {weights}) -> {out} {{
          %v = pphlo.dot %s, %w : ({selector}, {weights}) -> {out}
          return %v : {out}
        }}"""
        code = compile_generic(source)
        self.assertEqual(code.count('"hal.b2a"'), 1)
        self.assertEqual(code.count('"hal.matmul_aa"'), 1)
        self.assertNotIn('"hal.slice"', code)
        self.assertNotIn('"hal.trunc_a"', code)
        restricted = dict(kernel='matmul_aa', semantic='ring.mmul', inputs='AA',
                          outputs='A', dtypes=['f32', 'f32'])
        fallback = compile_generic(source, self.write(restricted))
        self.assertNotIn('"hal.matmul_aa"', fallback)
        self.assertEqual(fallback.count('"hal.mul_aa"'), 7)

    def test_selector_signature_and_missing_requirement(self):
        program = (ROOT / 'native/tests/shares.mlir').read_text()
        code = compile_generic(program)
        self.assertEqual(code.count('"hal.a2b"'), 2)
        self.assertIn('"hal.mul_a1b"(%arg0, %arg3)', code)
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            verify_module(code.replace('hal.protocol = "aby3"', 'hal.protocol = "minimal"'), self.write())
        self.minimal['kernels'] = [k for k in self.minimal['kernels'] if k['kernel'] != 'b2a']
        with self.assertRaisesRegex(ValueError, 'missing required kernel b2a'):
            compile_generic(program, self.write())

    def test_multibit_value(self):
        t = 'tensor<4x!pphlo.secret<i32>>'
        code = compile_generic(f'''func.func @main(%x: {t}, %y: {t}) -> {t} {{
          %b = pphlo.and %x, %y : {t}
          %z = pphlo.multiply %x, %b : {t}
          return %z : {t}
        }}''')
        self.assertNotIn('mul_a1b', code)
        self.assertIn('hal.b2a', code)
        forged = code.replace('"hal.mul_aa"(%arg0, %3)', '"hal.mul_a1b"(%arg0, %2)').replace(
            '"hal.mul_a1b"(%arg0, %2) : (tensor<4xi32, #hal.A>, tensor<4xi32, #hal.A>)',
            '"hal.mul_a1b"(%arg0, %2) : (tensor<4xi32, #hal.A>, tensor<4xi32, #hal.B>)')
        self.assertNotEqual(forged, code)
        with self.assertRaisesRegex(ValueError, 'precondition'):
            verify_module(forged)

    def test_custom_call_target(self):
        t = 'tensor<2x!pphlo.secret<i32>>'
        source = f'''func.func @main(%x: {t}) -> {t} {{
          %v = pphlo.custom_call @vendor.test(%x) {{vendor.mode = "fast"}} : ({t}) -> {t}
          return %v : {t}
        }}'''
        cap = dict(kernel='vendor_test', semantic='pphlo.custom_call:vendor.test',
                   inputs='A', outputs='A', attrs={'vendor.mode': '"fast"'})
        code = compile_generic(source, self.write(cap))
        self.assertIn('source_attrs', code)
        self.assertIn('vendor.mode = "fast"', code)
        with self.assertRaisesRegex(ValueError, 'no lowering|unsupported'):
            compile_generic(source.replace('@vendor.test', '@vendor.other'), self.profile)

        notify = f'''func.func @main(%x: {t}) {{
          pphlo.custom_call @spu.dbg_print(%x) : ({t}) -> ()
          return
        }}'''
        effect = dict(kernel='notify', semantic='pphlo.custom_call:spu.dbg_print',
                      inputs='A', outputs='')
        self.assertIn('kernel = "notify"', compile_generic(notify, self.write(effect)))
        fallback = compile_generic(notify, self.write({**effect, 'outputs': 'A'}))
        self.assertIn('hal.dbg_print', fallback)

    def test_raw_sum_of_bits_is_not_a_bit(self):
        a, b, word = 'tensor<i1, #hal.A>', 'tensor<i1, #hal.B>', 'tensor<i32, #hal.A>'
        code = f'''module attributes {{hal.version = 2 : i64, hal.protocol = "aby3",
                                       hal.target = "FM64/fxp18"}} {{
          func.func @main(%x: {word}, %p: {b}) -> {word} {{
            %pa = "hal.b2a"(%p) : ({b}) -> {a}
            %sum = "hal.add_aa"(%pa, %pa) : ({a}, {a}) -> {a}
            %bits = "hal.a2b"(%sum) : ({a}) -> {b}
            %value = "hal.mul_a1b"(%x, %bits) : ({word}, {b}) -> {word}
            return %value : {word}
          }}
        }}'''
        with self.assertRaisesRegex(ValueError, 'precondition'):
            verify_module(code)

    def test_branch_and_loop_representations(self):
        t = 'tensor<4x!pphlo.secret<i32>>'
        program = f'''func.func @main(%cond: tensor<i1>, %x: {t}, %y: {t}) -> {t} {{
          %branch = "pphlo.if"(%cond) ({{
            %b = pphlo.and %x, %y : {t}
            pphlo.return %b : {t}
          }}, {{
            %a = pphlo.multiply %x, %y : {t}
            pphlo.return %a : {t}
          }}) : (tensor<i1>) -> {t}
          %loop = pphlo.while(%carry = %branch): {t}
            cond {{ pphlo.return %cond : tensor<i1> }}
            do {{
              %b = pphlo.xor %carry, %y : {t}
              pphlo.return %b : {t}
            }}
          return %loop : {t}
        }}'''
        code = compile_generic(program)
        self.assertIn('scf.if', code)
        self.assertIn('scf.while', code)
        self.assertEqual(code.count('"hal.b2a"'), 2)
        verify_module(code)

    def test_widened_predicate(self):
        bit, word = 'tensor<4x!pphlo.secret<i1>>', 'tensor<4x!pphlo.secret<i32>>'
        code = compile_generic(f'''func.func @main(%x: {word}, %p: {bit}) -> {word} {{
          %b = pphlo.convert %p : ({bit}) -> {word}
          %v = pphlo.multiply %x, %b : {word}
          return %v : {word}
        }}''')
        self.assertIn('"hal.mul_a1b"', code)
        self.assertNotIn('"hal.b2a"', code)
