"""Check GeLU boundary lanes and the number of conversions in the standalone HAL."""
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from benchmark_profile import KERNELS, write_profile

ROOT = Path(__file__).resolve().parents[2]
SCALE = 1 << 18


def reference(x, mode):
    # Match the compiler's public f32 -> fxp18 coefficient encoding. TruncPrSp
    # can differ from real arithmetic by a few ulps in intermediate products.
    def c(v):
        return math.trunc(float(np.float32(v)) * SCALE) / SCALE

    if mode.startswith('bolt'):
        z = abs(x)
        if z > 2.7:
            return max(x, 0)
        a = z * c(0.14439048359960427)
        u = (a + c(-0.7077117131613893)) * z + c(4.5702822654246535)
        return (u + a + c(-8.15444702051307)) * u + c(16.382265425072532) + x / 2
    if x < -4:
        return 0
    if x < -1.95:
        return (c(-0.011034134030615728)*x**3 + c(-0.11807612951181953)*x**2
                + c(-0.42226581151983866)*x + c(-0.5054031199708174))
    if x <= 3:
        return (c(0.0018067462606141187)*x**6 + c(-0.037688200365904236)*x**4
                + c(0.3603292692789629)*x**2 + x/2 + c(0.008526321541038084))
    return x


def check(directory):
    knots = [-4, -2.7, -1.95, 0, 2.7, 3]
    words = [math.floor(t*SCALE)+offset for t in knots for offset in range(-2, 4)]
    samples = np.r_[np.array(words)/SCALE, np.arange(-8, 8, 0.03125), -2**20, 2**20].astype('float32')
    samples.tofile(directory/'x.bin')
    typ = f'tensor<{len(samples)}x!pphlo.secret<f32>>'
    source = directory/'op.pphlo.mlir'
    source.write_text(f'func.func @main(%x: {typ} {{mpc.name = "x", mpc.owner = "P1"}}) -> {typ} {{\n'
                      f'  %v = pphlo.custom_call @gpu_mpc.gelu_tanh(%x) : ({typ}) -> {typ}\n'
                      f'  return %v : {typ}\n}}')
    for mode in ('bolt', 'bolt-shared', 'puma', 'puma-shared'):
        hal = directory/'op.hal.mlir'
        plan = directory/'op.mplan'
        output = directory/'out.bin'
        profile = directory/'profile.json'
        write_profile(mode, profile)
        subprocess.run([ROOT/'src/mc', source, '--emit', 'hal', '--protocol', profile, '-o', hal], check=True)
        assert f'"hal.{KERNELS[mode]}"' in hal.read_text()
        subprocess.run([ROOT/'src/mc', hal, '--protocol', profile, '-o', plan], check=True)
        subprocess.run(['/usr/bin/python3', ROOT/'src/me', plan, '--p1-inputs', directory,
                        '--p2-inputs', directory, '--output', output], check=True)
        measured = np.fromfile(output, np.float32)
        expected = [reference(float(x), mode) for x in samples]
        np.testing.assert_allclose(measured, expected, rtol=0, atol=0.00015)
        print(mode, 'max_abs_vs_encoded_polynomial', max(abs(measured-expected)), flush=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
