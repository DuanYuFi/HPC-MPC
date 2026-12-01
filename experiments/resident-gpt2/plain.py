"""Time ten uncached greedy steps with FP32 parameters and prompt resident on GPU."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


def torch_runner(work, src):
    import torch
    sys.path.insert(0, str(src))
    from gpt2_model import GPT2
    model = GPT2().eval()
    for name, tensor in model.state_dict().items():
        raw = np.fromfile(work / 'weights' / (name + '.bin'), np.float32)
        tensor.copy_(torch.from_numpy(raw.reshape(tensor.shape)))
    model.cuda()
    prompt = torch.from_numpy(np.fromfile(work / 'tokens/input0.bin', np.int32)).reshape(1, 7).cuda()
    torch.cuda.synchronize()

    @torch.inference_mode()
    def run():
        ids = prompt
        for _ in range(10):
            n = ids.shape[1]
            pos = torch.arange(n, device=ids.device)
            future = pos[:, None] < pos[None, :]
            x = model.wte(ids) + model.wpe.weight[:n]
            for block in model.h:
                x = block(x, future)
            logits = torch.nn.functional.linear(model.ln_f(x), model.wte.weight)
            ids = torch.cat((ids, logits[:, -1].argmax(-1, keepdim=True).int()), dim=1)
        return ids.cpu().numpy(), logits.cpu().numpy()
    return run


def flax_runner(work, src):
    import jax
    import jax.numpy as jnp
    sys.path.insert(0, str(src.parent / 'experiments/spu-gpt2-comparison'))
    from benchmark import load_model
    model, host, _, tokens = load_model(work)
    gpu, = jax.devices('gpu')
    params, prompt = jax.block_until_ready(jax.device_put((host, tokens), gpu))

    def run():
        ids = prompt
        for _ in range(10):
            logits = model(input_ids=ids, params=params).logits
            ids = jnp.concatenate((ids, jnp.argmax(logits[:, -1], axis=-1, keepdims=True)), axis=1)
        return jax.device_get((ids, logits))
    return run


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['torch', 'flax'])
    parser.add_argument('work', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    src = args.work.resolve().parents[1] / 'src'
    run = (torch_runner if args.mode == 'torch' else flax_runner)(args.work, src)
    reference = np.load(args.work / 'plain-output.npz')
    rows = []
    for i in range(22):
        begin = time.monotonic_ns()
        ids, logits = run()
        elapsed = (time.monotonic_ns() - begin) / 1e6
        assert logits.shape == (1, 16, 50257) and ids.shape == (1, 17)
        assert np.array_equal(ids, reference['ids']) and np.isfinite(logits).all()
        rows.append(dict(ms=elapsed, max_abs=float(np.abs(logits-reference['logits']).max()), ids=ids.tolist()))
    args.output.write_text(json.dumps(rows, indent=2)+'\n')
