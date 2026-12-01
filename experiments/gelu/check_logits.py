"""Isolate the effect of the GeLU approximation in the original FP32 model."""
import argparse
import json
from pathlib import Path
from runpy import run_path
import sys
from unittest.mock import patch

import numpy as np
import torch


def activation(x, mode):
    if mode == 'bolt':
        z = x.abs()
        a = 0.14439048359960427*z
        u = (a - 0.7077117131613893)*z + 4.5702822654246535
        central = (u+a-8.15444702051307)*u + 16.382265425072532 + x/2
        return torch.where(z <= 2.7, central, x.relu())
    left = ((-0.011034134030615728*x - 0.11807612951181953)*x - 0.42226581151983866)*x - 0.5054031199708174
    z = x.square()
    middle = ((0.0018067462606141187*z - 0.037688200365904236)*z + 0.3603292692789629)*z + x/2 + 0.008526321541038084
    return torch.where(x < -4, 0., torch.where(x < -1.95, left, torch.where(x <= 3, middle, x)))


@torch.inference_mode()
def check(root, size):
    src = Path(__file__).resolve().parents[2]/'src'
    sys.path.insert(0, str(src))
    data = root/size/'data'
    model = run_path(str(src/f'gpt2-{size}.py'))['model_factory']().eval().cuda()
    for name, weight in model.state_dict().items():
        raw = np.fromfile(data/'weights'/f'{name}.bin', np.float32).reshape(weight.shape)
        weight.copy_(torch.from_numpy(raw))
    rows = []
    for i in (0, 1):
        ids = torch.from_numpy(np.fromfile(data/f'tokens{i}'/'input0.bin', np.int32).reshape(2,8)).cuda()
        reference = np.load(data/f'ref{i}.npy')
        original = model(ids).cpu().numpy()
        np.testing.assert_allclose(original, reference, rtol=0, atol=1e-5)
        for mode in ('bolt', 'puma'):
            with patch.object(torch.nn.functional, 'gelu', lambda x, **kw: activation(x, mode)):
                logits = model(ids).cpu().numpy()
            diff = abs(logits-reference)
            rows.append(dict(tokens=i, mode=mode, max_abs=float(diff.max()), mae=float(diff.mean())))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    results = {s: check(args.directory, s) for s in ('small', 'medium')}
    print(json.dumps(results, indent=2))
