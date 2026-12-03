import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from jax._src.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir

from .compiler import compile_generic, parser_command, verify_module


class HalLoweringTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('SPU_SOURCE'), 'set SPU_SOURCE to the 0.9.3b0 source tree')
    def test_upstream_executor_programs(self):
        tests = (Path(os.environ['SPU_SOURCE']) /
                 'libspu/device/pphlo/pphlo_executor_test.cc').read_text()
        programs = 0
        native = Path(__file__).resolve().parents[2] / 'bazel-bin/src/pphlo_to_hal/hal_reference/check'
        check = Path(os.environ.get('SPU_HAL_CHECK', native))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'input.mlir'
            cases = re.split(r'TEST_P\(ExecutorTest, (\w+)\)', tests)[1:]
            for name, body in zip(cases[::2], cases[1::2], strict=True):
                for source in re.findall(r'R"\((.*?)\)"', body, re.S):
                    if 'func.func' not in source or 'pphlo.' not in source:
                        continue
                    with self.subTest(case=name):
                        path.write_text(source)
                        proc = subprocess.run(parser_command(path), capture_output=True, text=True)
                        if name == 'InvalidIR':
                            self.assertNotEqual(proc.returncode, 0)
                        else:
                            self.assertEqual(proc.returncode, 0, proc.stderr)
                            for target in ('minimal', 'aby3'):
                                profile = Path(__file__).parent / 'protocols' / f'{target}.json'
                                result = compile_generic(proc.stdout, profile)
                                if check.is_file():
                                    hal = path.with_suffix('.hal.mlir')
                                    hal.write_text(result)
                                    run = subprocess.run([check, path, hal, '--protocol', profile],
                                                         capture_output=True, text=True, timeout=60)
                                    self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
                            programs += 1
        self.assertEqual(programs, 88)

    def test_mixed_relu(self):
        public = 'tensor<3xf32>'
        secret = 'tensor<3x!pphlo.secret<f32>>'
        pred = 'tensor<3x!pphlo.secret<i1>>'
        result = compile_generic(f"""module {{
          func.func @main(%x: {secret}, %zero: {public}) -> {secret} {{
            %p = "pphlo.less"(%zero, %x) : ({public}, {secret}) -> {pred}
            %y = "pphlo.multiply"(%p, %x) : ({pred}, {secret}) -> {secret}
            return %y : {secret}
          }}
        }}""")
        with make_ir_context() as ctx:
            ctx.allow_unregistered_dialects = True
            mod = ir.Module.parse(result)
            verify_module(mod)
            body = list(mod.body.operations)[0].body.blocks[0]
            operations = [view.operation for view in body.operations]
            mul = next(op for op in operations if op.name == 'hal.mul_a1b')
            self.assertEqual(mul.operands[0], body.arguments[0])
            self.assertEqual(mul.operands[1].owner.name, 'hal.msb_a2b')
            self.assertEqual(operations[-1].operands[0], mul.result)

    def test_product_scales(self):
        for lhs, rhs in [('f32', 'f32'), ('f32', 'i32'), ('i32', 'f32'), ('i32', 'i32')]:
            with self.subTest(lhs=lhs, rhs=rhs):
                result = 'f32' if 'f32' in (lhs, rhs) else 'i32'
                x, y, out = [f'tensor<4x!pphlo.secret<{dt}>>' for dt in (lhs, rhs, result)]
                code = compile_generic(f'''func.func @main(%x: {x}, %y: {y}) -> {out} {{
                    %r = pphlo.multiply %x, %y : ({x}, {y}) -> {out}
                    return %r : {out}
                }}''')
                self.assertEqual(code.count('"hal.mul_aa"'), 1)
                self.assertEqual(code.count('"hal.trunc_a"'), int(lhs == rhs == 'f32'))
                if lhs == rhs == 'f32':
                    self.assertIn('bits = 18', code)
                    self.assertIn('tensor<4xi64, #hal.A>', code)

    def test_tiny_fixed_constant_product(self):
        coeff = 'tensor<4xf32>'
        out = 'tensor<4x!pphlo.secret<f32>>'
        for profile, kernel in [('minimal', 'mul_aa'), ('aby3', 'mul_ap')]:
            path = Path(__file__).parent / 'protocols' / f'{profile}.json'
            for dt in ('i32', 'f32'):
                x = f'tensor<4x!pphlo.secret<{dt}>>'
                for args, types in [('%x, %k', f'{x}, {coeff}'), ('%k, %x', f'{coeff}, {x}')]:
                    with self.subTest(profile=profile, dtype=dt, args=args):
                        code = compile_generic(f'''func.func @main(%x: {x}) -> {out} {{
                            %k = pphlo.constant dense<0.00000762939453125> : {coeff}
                            %r = pphlo.multiply {args} : ({types}) -> {out}
                            return %r : {out}
                        }}''', path)
                        self.assertEqual(code.count(f'"hal.{kernel}"'), 1)
                        self.assertEqual(code.count('"hal.trunc_a"'), int(dt == 'f32'))
                        if dt == 'f32':
                            # 2^-17 = 0.5 * 2^-16, so the fused truncation shifts 18 + 16 bits.
                            self.assertIn('bits = 34', code)

    def test_public_division(self):
        secret, public = 'tensor<4x!pphlo.secret<f32>>', 'tensor<4xf32>'
        widths = [(768, 174763, 27), (-768, -174763, 27),
                  (1024, 1, 10), (1280, 209715, 28), (0.25, 4, 0)]
        for value, multiplier, shift in widths:
            with self.subTest(divisor=value):
                code = compile_generic(f'''func.func @main(%x: {secret}) -> {secret} {{
                    %d = pphlo.constant dense<{float(value)}> : tensor<f32>
                    %y = "pphlo.broadcast"(%d) {{broadcast_dimensions = array<i64>}}
                         : (tensor<f32>) -> {public}
                    %r = "pphlo.divide"(%x, %y) : ({secret}, {public}) -> {secret}
                    return %r : {secret}
                }}''')
                self.assertEqual(code.count('"hal.trunc_a"'), int(shift != 0))
                self.assertEqual(code.count('"hal.mul_ap"'), int(multiplier != 1))
                if multiplier != 1:
                    self.assertIn(f'dense<{multiplier}>', code)
                if shift:
                    self.assertIn(f'bits = {shift} : i64', code)
        source = f'''func.func @main(%x: {secret}, %d: {public}) -> {secret} {{
            %r = "pphlo.divide"(%x, %d) : ({secret}, {public}) -> {secret}
            return %r : {secret}
        }}'''
        dynamic = compile_generic(source)
        self.assertEqual(dynamic.count('"hal.round_div_pp"'), 1)
        self.assertEqual(dynamic.count('"hal.trunc_a"'), 2)
        self.assertEqual(dynamic.count('"hal.mul_ap"'), 3)
        self.assertNotIn('"hal.a2p"', dynamic)
        minimal = Path(__file__).parent / 'protocols' / 'minimal.json'
        self.assertNotIn('"hal.round_div_pp"', compile_generic(source, minimal))

    def test_rejects_residual_and_secret_host_math(self):
        for op, msg in [('hal.less', 'unknown|unregistered'), ('hal._sub', 'unknown|unregistered'),
                        ('hal.mul_aa', 'raw i64'), ('hal.public', 'public tensors')]:
            typ = 'tensor<f32, #hal.A>'
            attrs = ' {semantic = "public_exp"}' if op == 'hal.public' else ''
            values = '%x' if attrs else '%x, %x'
            types = typ if attrs else f'{typ}, {typ}'
            with self.subTest(op=op), self.assertRaisesRegex(ValueError, msg):
                verify_module(f'''module attributes {{hal.version = 2 : i64, hal.protocol = "aby3",
                        hal.target = "FM64/fxp18"}} {{func.func @bad(%x: {typ}) -> {typ} {{
                    %0 = "{op}"({values}){attrs} : ({types}) -> {typ}
                    return %0 : {typ}
                }}}}''')

    def test_properties_and_odd_reduction(self):
        result = compile_generic("""module {
          func.func @main(%x: tensor<2x5xi32>, %z: tensor<i32>) -> tensor<2xi32> {
            %0 = "pphlo.reduce"(%x, %z) <{dimensions = array<i64: 1>}> ({
            ^bb0(%left: tensor<i32>, %right: tensor<i32>):
              %s = "pphlo.add"(%left, %right) : (tensor<i32>, tensor<i32>) -> tensor<i32>
              "pphlo.return"(%s) : (tensor<i32>) -> ()
            }) : (tensor<2x5xi32>, tensor<i32>) -> tensor<2xi32>
            return %0 : tensor<2xi32>
          }
        }""")
        self.assertEqual(result.count('semantic = "ring.add"'), 3)
        self.assertIn('tensor<2x2xi32>', result)

    def test_diagnostics(self):
        for op in ['"pphlo.case"(%x)', '"pphlo.custom_call"(%x) {call_target_name = "unknown"}']:
            with self.subTest(op=op), self.assertRaisesRegex(ValueError, 'where.mlir'):
                compile_generic('module { func.func @main(%x: tensor<i32>) -> tensor<i32> {'
                                f'%0 = {op} : (tensor<i32>) -> tensor<i32> loc("where.mlir":5:2) '
                                'return %0 : tensor<i32> }}')

    def test_verifier_rejects_dropped_secrecy(self):
        with self.assertRaisesRegex(ValueError, 'result share mismatch'):
            verify_module('''module attributes {hal.protocol = "aby3", hal.target = "FM64/fxp18", hal.version = 2 : i64} {
              func.func @bad(%x: tensor<f32, #hal.B>) -> tensor<f32> {
                %0 = "hal.b2a"(%x) : (tensor<f32, #hal.B>) -> tensor<f32>
                return %0 : tensor<f32>
              }}''')

    def test_cli_mlp(self):
        root = Path(__file__).resolve().parents[2]
        native = root / 'build/native-pphlo/pphlo.mlir'
        if not native.exists() or not shutil.which(parser_command(native)[0]):
            self.skipTest('requires compiled MLP and SPU 0.9.3b0 spu-opt')
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'hal.mlir'
            subprocess.run([sys.executable, str(root / 'src/mc.py'),
                            str(native), '--emit', 'hal', '-o', str(output)], check=True)
            code = output.read_text()
            self.assertEqual(code.count('"hal.matmul_aa"'), 2)
            self.assertEqual(code.count('"hal.trunc_a"'), 2)
            self.assertIn('"hal.msb_a2b"', code)
            self.assertIn('tensor<128xi64, #hal.A>', code)
            self.assertNotIn('"pphlo.', code)
            check = os.environ.get('SPU_HAL_CHECK', root / 'bazel-bin/src/pphlo_to_hal/hal_reference/check')
            if Path(check).is_file():
                subprocess.run([check, native, output], check=True)


class HalExecutionTest(unittest.TestCase):
    def run_program(self, source, mode=None):
        root = Path(__file__).resolve().parents[2]
        check = os.environ.get('SPU_HAL_CHECK', root / 'bazel-bin/src/pphlo_to_hal/hal_reference/check')
        if not Path(check).is_file():
            self.skipTest('requires native ABY3 HAL reference adapter')
        with tempfile.TemporaryDirectory() as tmp:
            pphlo, hal = [Path(tmp) / name for name in ('pphlo.mlir', 'hal.mlir')]
            pphlo.write_text(source)
            for name in ('minimal', 'aby3'):
                profile = Path(__file__).parent / 'protocols' / f'{name}.json'
                subprocess.run([sys.executable, root / 'src/mc.py', pphlo, '--emit', 'hal', '-o', hal,
                                '--protocol', profile], check=True)
                subprocess.run([check, pphlo, hal, '--protocol', profile] + ([mode] if mode else []), check=True)

    def test_intrinsic_topk_and_gather(self):
        self.run_program("""func.func @main(%x: tensor<6xi32>) -> (tensor<2xi32>, tensor<2xi32>) {
          %k = pphlo.custom_call @mhlo.topk(%x) {
            mhlo.attributes = {k = 2 : i64, largest = true, value_only = true}
          } : (tensor<6xi32>) -> tensor<2xi32>
          %indices = pphlo.constant dense<[[0], [5]]> : tensor<2x1xi32>
          %g = pphlo.custom_call @spu.gather(%x, %indices) {
            pphlo.attributes = {index_vector_dim = 1 : i64, slice_sizes = array<i64: 1>,
              start_index_map = array<i64: 0>, offset_dims = array<i64>,
              collapsed_slice_dims = array<i64: 0>}
          } : (tensor<6xi32>, tensor<2x1xi32>) -> tensor<2xi32>
          return %k, %g : tensor<2xi32>, tensor<2xi32>
        }""")

    def test_secret_topk_partitions_and_indices(self):
        # Quickselect can permute each partition. Compare its two order
        # statistics and check each selected index against the source tensor.
        src = 'tensor<7x!pphlo.secret<i32>>'
        vals = 'tensor<4x!pphlo.secret<i32>>'
        ids = 'tensor<4x!pphlo.secret<i64>>'
        val = 'tensor<1x!pphlo.secret<i32>>'
        idx = 'tensor<1x!pphlo.secret<i64>>'
        scalar = 'tensor<!pphlo.secret<i64>>'
        pred = 'tensor<1x!pphlo.secret<i1>>'
        types = ', '.join([val, val] + [pred] * 4)
        body = [f'func.func @main(%x: {src}) -> ({types}) {{',
                f'%v, %i = pphlo.custom_call @mhlo.topk(%x) {{mhlo.attributes = '
                f'{{k = 2 : i64, k_hi = 4 : i64, largest = true}}}} : ({src}) -> ({vals}, {ids})']
        for j in range(4):
            bounds = (f'start_indices = array<i64: {j}>, limit_indices = array<i64: {j + 1}>, '
                      'strides = array<i64: 1>')
            body.extend([f'%v{j} = "pphlo.slice"(%v) {{{bounds}}} : ({vals}) -> {val}',
                         f'%i{j} = "pphlo.slice"(%i) {{{bounds}}} : ({ids}) -> {idx}',
                         f'%p{j} = pphlo.reshape %i{j} : ({idx}) -> {scalar}',
                         f'%from{j} = pphlo.dynamic_slice %x, %p{j} sizes = [1] : ({src}, {scalar}) -> {val}',
                         f'%ok{j} = "pphlo.equal"(%v{j}, %from{j}) : ({val}, {val}) -> {pred}'])
        body.append(f'return %v1, %v3, %ok0, %ok1, %ok2, %ok3 : {types} }}')
        self.run_program('\n'.join(body))

    def test_secret_nonlinear(self):
        t = 'tensor<8x!pphlo.secret<f32>>'
        ops = ['exponential', 'log', 'divide', 'reciprocal', 'rsqrt', 'sqrt', 'sine', 'cosine',
               'tanh', 'atan2', 'power', 'logistic', 'erf', 'log_plus_one']
        expressions = []
        for i, op in enumerate(ops):
            if op == 'erf':
                expr = f'pphlo.custom_call @mhlo.erf(%x) : ({t}) -> {t}'
            elif op in ('divide', 'power', 'atan2'):
                expr = f'"pphlo.{op}"(%x, %y) : ({t}, {t}) -> {t}'
            else:
                expr = f'"pphlo.{op}"(%x) : ({t}) -> {t}'
            expressions.append(f'%r{i} = {expr}')
        types = ', '.join([t] * len(ops))
        results = ', '.join(f'%r{i}' for i in range(len(ops)))
        self.run_program(f'func.func @main(%x: {t}, %y: {t}) -> ({types}) {{\n' +
                         '\n'.join(expressions) + f'\nreturn {results} : {types}\n}}', '--bounded-math')

    def test_single_probabilistic_product(self):
        t = 'tensor<32x!pphlo.secret<f32>>'
        self.run_program(f"""func.func @main(%x: {t}) -> {t} {{
            %r = pphlo.multiply %x, %x : {t}
            return %r : {t}
        }}""", '--single-product')

    def test_uniform(self):
        self.run_program("""func.func @main() -> tensor<256xf32> {
            %lo = pphlo.constant dense<0.0> : tensor<f32>
            %hi = pphlo.constant dense<1.0> : tensor<f32>
            %r = "pphlo.rng"(%lo, %hi) : (tensor<f32>, tensor<f32>) -> tensor<256xf32>
            return %r : tensor<256xf32>
        }""", '--uniform-unit')

    def test_secret_input_public_weights(self):
        x, w, out = 'tensor<2x3x!pphlo.secret<f32>>', 'tensor<3x4xf32>', 'tensor<2x4x!pphlo.secret<f32>>'
        self.run_program(f"""func.func @main(%x: {x}, %w: {w}) -> {out} {{
            %y = pphlo.dot %x, %w : ({x}, {w}) -> {out}
            return %y : {out}
        }}""")

    def test_structured_loop(self):
        self.run_program("""func.func @main(%arg0: tensor<i32>) -> tensor<i32> {
          %zero = pphlo.constant dense<0> : tensor<i32>
          %one = pphlo.constant dense<1> : tensor<i32>
          %three = pphlo.constant dense<3> : tensor<i32>
          %i, %result = pphlo.while(%x = %zero, %y = %arg0): tensor<i32>, tensor<i32>
            cond {
              %p = pphlo.less %x, %three : (tensor<i32>, tensor<i32>) -> tensor<i1>
              pphlo.return %p : tensor<i1>
            } do {
              %next = pphlo.add %x, %one : tensor<i32>
              %sum = pphlo.add %y, %x : tensor<i32>
              pphlo.return %next, %sum : tensor<i32>, tensor<i32>
            }
          return %result : tensor<i32>
        }""")
