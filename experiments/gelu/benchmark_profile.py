"""Build the ABY3 capability profile for one GeLU benchmark variant."""
import argparse
import json
from pathlib import Path

KERNELS = {'bolt': 'gelu_a', 'bolt-shared': 'gelu_bolt_shared_a',
           'puma': 'gelu_puma_a', 'puma-shared': 'gelu_puma_shared_a'}


def write_profile(mode, output):
    root = Path(__file__).resolve().parents[2]
    profile = json.loads((root/'src/pphlo_to_hal/protocols/aby3.json').read_text())
    gelu = next(k for k in profile['kernels'] if k['kernel'] == 'gelu_a')
    if mode == 'tanh':
        profile['kernels'].remove(gelu)
    else:
        gelu['kernel'] = KERNELS[mode]
    output.write_text(json.dumps(profile)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['tanh', *KERNELS])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    write_profile(args.mode, args.output)
