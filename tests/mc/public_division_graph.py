"""Compile fixed-point division and check reconstructed three-party results."""
import argparse
from fractions import Fraction
from pathlib import Path
import random
import struct
import subprocess
import tempfile


def check(compiler, fixture):
    scale = 1 << 18
    mask = (1 << 64) - 1
    divisors = [-768, .25, 0, 1024, -3 / scale, 3 / scale, 1.75, -1280]
    words = [9540189 * scale, -101, 453, -(1 << 36) + 1,
             (1 << 35) - 1, -(1 << 35) + 1, (1 << 44) - 1, -10001]
    secret, public = 'tensor<8x!pphlo.secret<f32>>', 'tensor<8xf32>'
    values = ', '.join(str(float(d)) for d in divisors)
    program = f'''func.func @main(%x: {secret}) -> {secret} {{
        %d = pphlo.constant dense<[{values}]> : {public}
        %r = "pphlo.divide"(%x, %d) : ({secret}, {public}) -> {secret}
        return %r : {secret}
    }}'''
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        ir = subprocess.check_output([compiler, '-'], input=program, text=True)
        assert ir.count('"hal.round_div_pp"') == 1
        assert ir.count('"hal.mul_ap"') == 3 and ir.count('"hal.trunc_a"') == 2
        hal = work / 'divide.mlir'
        hal.write_text(ir)
        rng = random.Random(768)
        for _ in range(3):
            a = [rng.getrandbits(64) for x in words]
            b = [rng.getrandbits(64) for x in words]
            c = [(x - u - v) & mask for x, u, v in zip(words, a, b)]
            for p in range(3):
                for slot in range(2):
                    share = (a, b, c)[(p + slot) % 3]
                    (work / f'P{p + 1}.arg0.{slot}.bin').write_bytes(struct.pack('<8Q', *share))
            subprocess.run([fixture, hal, work, '--repeat'], stdout=subprocess.DEVNULL, check=True)
            for result in ('out0', 'repeat0'):
                parts = [[struct.unpack('<8Q', (work / f'P{p + 1}.{result}.{s}.bin').read_bytes())
                          for s in range(2)] for p in range(3)]
                for p in range(3):
                    assert parts[p][1] == parts[(p + 1) % 3][0]
                for i, (x, d) in enumerate(zip(words, divisors)):
                    q = sum(parts[p][0][i] for p in range(3)) & mask
                    q = q - (1 << 64) if q >> 63 else q
                    if d == 0:
                        assert q == 0
                    else:
                        ideal = Fraction(x) / Fraction(d)
                        assert abs(q - ideal) < 2 + Fraction(abs(x), 1 << 36), (x, d, q, ideal)
                        if d == .25:
                            assert q == x * 4


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('compiler', type=Path)
    parser.add_argument('fixture', type=Path, help='aby3_cpu_fixture or aby3_gpu_fixture')
    args = parser.parse_args()
    check(args.compiler.resolve(), args.fixture.resolve())
    print('mixed public division passed on eight lanes, three sharings and two PRG intervals')
