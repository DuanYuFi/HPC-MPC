"""Run both rsqrt lowerings on replicated FM64 inputs and check all output slots."""
import argparse
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile


def check(compiler, fixture, profile):
    rng = random.Random(18)
    scale, mask = 1 << 18, (1 << 64) - 1
    words = [0, mask]
    for bit in range(64):
        base = 1 << bit
        words.extend([base, base | rng.getrandbits(bit), 2 * base - 1])
    n = len(words)
    tensor = f'tensor<{n}x!pphlo.secret<f32>>'
    source = f'''func.func @main(%x: {tensor}) -> {tensor} {{
      %r = "pphlo.rsqrt"(%x) : ({tensor}) -> {tensor}
      return %r : {tensor}
    }}'''
    pack = struct.Struct(f'<{n}Q')
    a = [rng.getrandbits(64) for _ in words]
    b = [rng.getrandbits(64) for _ in words]
    shares = [a, b, [(x - y - z) & mask for x, y, z in zip(words, a, b)]]
    spec = json.loads(profile.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for party in range(3):
            for slot in range(2):
                name = work / f'P{party + 1}.arg0.{slot}.bin'
                name.write_bytes(pack.pack(*shares[(party + slot) % 3]))
        for use_packed in (True, False):
            if not use_packed:
                spec['kernels'] = [k for k in spec['kernels'] if k['kernel'] != 'rsqrt_factors_b']
            config = work / 'profile.json'
            config.write_text(json.dumps(spec))
            ir = subprocess.check_output([compiler, '--protocol', config, '-'], text=True, input=source)
            assert ir.count('"hal.rsqrt_factors_b"') == int(use_packed)
            assert ir.count('"hal.b2a"') == (1 if use_packed else 3)
            program = work / 'rsqrt.hal'
            program.write_text(ir)
            subprocess.run([fixture, program, work, '--repeat'], check=True, stdout=subprocess.DEVNULL)
            worst = 0.
            for result in ('out0', 'repeat0'):
                slots = [[pack.unpack((work / f'P{party+1}.{result}.{s}.bin').read_bytes())
                          for s in range(2)] for party in range(3)]
                for party in range(3):
                    assert slots[party][1] == slots[(party+1) % 3][0]
                for i, x in enumerate(words):
                    value = sum(row[0][i] for row in slots) & mask
                    if x == 0 or x >= 1 << 35:
                        assert value == 0, (x, value)
                    else:
                        error = abs((value / scale) * math.sqrt(x / scale) - 1)
                        assert error <= .0018884, (x, value, error)
                        worst = max(worst, error)
            print(f'packed={use_packed} lanes={n} batches=2 max_relative_error={worst:.9g}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('compiler', type=Path)
    parser.add_argument('fixture', type=Path, help='aby3_cpu_fixture or aby3_gpu_fixture')
    default = Path(__file__).resolve().parents[2] / 'src/pphlo_to_hal/protocols/aby3.json'
    parser.add_argument('--profile', type=Path, default=default)
    args = parser.parse_args()
    check(args.compiler.resolve(), args.fixture.resolve(), args.profile)
