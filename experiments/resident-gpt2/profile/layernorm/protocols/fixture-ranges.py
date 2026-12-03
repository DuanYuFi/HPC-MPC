"""Measure LN input ranges on the public plaintext GPT-2 fixtures."""
import argparse
import json
from pathlib import Path
from runpy import run_path
import sys

import numpy as np
import torch

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("src", type=Path)
cli.add_argument("fixtures", type=Path, help="directory with small/medium/large data subtrees")
cli.add_argument("decode", type=Path)
args = cli.parse_args()
sys.path.insert(0, str(args.src))
torch.backends.cuda.matmul.allow_tf32 = False


@torch.inference_mode()
def measure(size, data, decode=False):
    model = run_path(str(args.src / f"gpt2-{size}.py"))["model_factory"]().eval()
    for name, tensor in model.state_dict().items():
        values = np.fromfile(data / "weights" / (name + ".bin"), np.float32)
        tensor.copy_(torch.from_numpy(values.reshape(tensor.shape)))
    model.cuda()
    samples = []

    def record(module, inputs):
        x = inputs[0].double()
        sums = x.sum(-1)
        squares = x.square().sum(-1)
        width = x.size(-1)
        variance = squares/width - (sums/width).square() + module.eps
        samples.append(torch.stack((sums.abs().max(), squares.max(), variance.min(), variance.max())))

    for module in model.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.register_forward_pre_hook(record)
    tokens = None
    for i in range(10 if decode else 2):
        if tokens is None or not decode:
            f = data / ("tokens" if decode else f"tokens{i}") / "input0.bin"
            tokens = torch.tensor(np.fromfile(f, np.int32)).reshape((1, 7) if decode else (2, 8)).cuda()
        logits = model(tokens)
        if decode:
            tokens = torch.cat((tokens, logits[:, -1].argmax(-1, keepdim=True).int()), dim=1)
        else:
            ref = np.load(data / f"ref{i}.npy")
            assert np.max(np.abs(logits.cpu().numpy()-ref)) < 0.002
    if decode:
        ref = np.load(data / "plain-output.npz")
        assert np.array_equal(tokens.cpu().numpy(), ref["ids"])
    a = torch.stack(samples).cpu().numpy()
    return dict(calls=len(samples), max_abs_row_sum=float(a[:, 0].max()),
                max_row_sum_squares=float(a[:, 1].max()), min_variance_eps=float(a[:, 2].min()),
                max_variance_eps=float(a[:, 3].max()))

results = {"pretrained-small-10step": measure("small", args.decode, True)}
for size in ("small", "medium", "large"):
    results[size] = measure(size, args.fixtures / size / "data")
print(json.dumps(results, indent=2))
