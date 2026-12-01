"""Compare stock FP32 and asynchronous per-operator CUDA event timing on one GPU."""
import argparse
from collections import defaultdict
from pathlib import Path
from runpy import run_path
import time

import numpy as np
import torch
import torch.nn.functional as F
from run import ROOT, SHAPE, compare, fixture_id, load_refs, save


def forward(model, ids, mark=None, *, one_hot=False):
    length = ids.shape[1]
    pos = torch.arange(length, device=ids.device)
    future = pos[:, None] < pos[None, :]
    if mark:
        mark("setup")
    if one_hot:
        vocab = torch.arange(model.wte.num_embeddings, device=ids.device, dtype=ids.dtype)
        selector = (ids.unsqueeze(-1) == vocab).to(model.wte.weight.dtype)
        h = selector @ model.wte.weight + model.wpe.weight[:length]
    else:
        h = model.wte(ids) + model.wpe.weight[:length]
    if mark:
        mark("embedding")
    for block in model.h:
        if mark is None:
            h = block(h, future)
            continue
        x = block.ln_1(h)
        mark("norm")
        batch, length, width = x.shape
        heads = block.attn.heads
        depth = width // heads
        qkv = block.attn.c_attn(x).reshape(batch, length, 3, heads, depth)
        mark("qkv")
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-1, -2)) * depth**-0.5
        mark("qk")
        visible = torch.where(future, scores[..., :1], scores)
        exp = (visible - visible.amax(dim=-1, keepdim=True)).exp().masked_fill(future, 0)
        probs = exp / exp.sum(dim=-1, keepdim=True)
        mark("softmax")
        x = (probs @ v).transpose(1, 2).reshape(batch, length, width)
        mark("pv")
        x = block.attn.c_proj(x)
        mark("att_out")
        h = h + x
        mark("residual")
        x = block.ln_2(h)
        mark("norm")
        x = block.mlp.c_fc(x)
        mark("mlp_up")
        x = F.gelu(x, approximate="tanh")
        mark("gelu")
        x = block.mlp.c_proj(x)
        mark("mlp_down")
        h = h + x
        mark("residual")
    x = model.ln_f(h)
    if mark:
        mark("norm")
    logits = F.linear(x, model.wte.weight)
    if mark:
        mark("lm")
    return logits


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--size", choices=["small", "medium", "small-one-block"], required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--warmup", type=int, default=2, help="per mode")
    cli.add_argument("--formal", type=int, default=20, help="per mode")
    args = cli.parse_args()
    if min(args.warmup, args.formal) < 2 or args.warmup % 2 or args.formal % 2:
        cli.error("use even warmup and formal counts to balance both token sets per mode")
    refs = load_refs(args.data)
    one_hot = args.size == "small-one-block"
    source = Path(__file__).with_name("one-block.py") if one_hot else ROOT / "src" / f"gpt2-{args.size}.py"
    entry = run_path(str(source))
    model = entry["model_factory"]().eval()
    for name, t in model.state_dict().items():
        array = np.fromfile(args.data / "weights" / (name + ".bin"), np.float32).reshape(t.shape)
        t.copy_(torch.from_numpy(array))
    torch.backends.cuda.matmul.allow_tf32 = False
    model.cuda()
    ids = [torch.from_numpy(np.fromfile(args.data / f"tokens{i}/input0.bin", np.int32))
           .reshape(2, 8).cuda() for i in (0, 1)]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5 + 12 * len(model.h))]
    for event in events:
        event.record()
    torch.cuda.synchronize()
    rows = []
    with torch.inference_mode():
        for i in range(2 * (args.warmup + args.formal)):
            # Two consecutive batches per mode let each mode see both inputs.
            profiled = i % 4 >= 2
            names = []

            def mark(name):
                names.append(name)
                events[len(names)].record()

            start = time.monotonic_ns()
            if profiled:
                events[0].record()
            logits = forward(model, ids[i % 2], mark if profiled else None, one_hot=one_hot).cpu().numpy()
            end = time.monotonic_ns()
            checks = compare(logits, refs[i % 2])
            if checks["max_abs"] > 0.0002:
                raise ValueError(f"incorrect full logits at batch {i}: {checks}")
            stages = defaultdict(float)
            if profiled:
                if len(names) + 1 != len(events):
                    raise ValueError("incomplete operator events")
                for j, name in enumerate(names):
                    stages[name] += events[j].elapsed_time(events[j+1])
            rows.append(dict(request=i, token_set=i%2, warmup=i<2*args.warmup, profiled=profiled,
                             ms=(end-start)/1e6, stages_ms=dict(stages), **checks))
    save(args.output, dict(model=args.size, embedding="one-hot" if one_hot else "gather", shape=SHAPE, fixture_sha256=fixture_id(args.data),
                           warmup_per_mode=args.warmup, formal_per_mode=args.formal,
                           gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                           timing="resident tensors through host-readable logits; FP32 events on current CUDA stream",
                           batches=rows))


if __name__ == "__main__":
    main()
