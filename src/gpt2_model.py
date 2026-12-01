"""Shared GPT-2 model and ABY3 task for equal-length, unpadded sequences."""
import argparse
import json
import sys
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.c_attn = nn.Linear(width, 3 * width)
        self.c_proj = nn.Linear(width, width)

    def forward(self, x, future):
        batch, length, width = x.shape
        depth = width // self.heads
        qkv = self.c_attn(x).reshape(batch, length, 3, self.heads, depth)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-1, -2)) * depth**-0.5
        # Use the first visible key to keep masked scores in the fixed-point
        # exponential's range. Future positions contribute exactly zero mass.
        visible = torch.where(future, scores[..., :1], scores)
        exp = (visible - visible.amax(dim=-1, keepdim=True)).exp().masked_fill(future, 0)
        probs = exp / exp.sum(dim=-1, keepdim=True)
        context = (probs @ v).transpose(1, 2).reshape(batch, length, width)
        return self.c_proj(context)


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.c_fc = nn.Linear(width, 4 * width)
        self.c_proj = nn.Linear(4 * width, width)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width)
        self.attn = Attention(width, heads)
        self.ln_2 = nn.LayerNorm(width)
        self.mlp = MLP(width)

    def forward(self, x, future):
        x = x + self.attn(self.ln_1(x), future)
        return x + self.mlp(self.ln_2(x))


class GPT2(nn.Module):
    def __init__(self, vocab=50257, positions=1024, width=768, heads=12, layers=12):
        super().__init__()
        self.wte = nn.Embedding(vocab, width)
        self.wpe = nn.Embedding(positions, width)
        self.h = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.ln_f = nn.LayerNorm(width)

    def forward(self, token_ids):
        length = token_ids.shape[1]
        positions = torch.arange(length, device=token_ids.device)
        future = positions[:, None] < positions[None, :]
        # Oblivious lookup: the private IDs never index into P1's weight table.
        vocab = torch.arange(self.wte.num_embeddings, device=token_ids.device,
                             dtype=token_ids.dtype)
        selector = (token_ids.unsqueeze(-1) == vocab).to(self.wte.weight.dtype)
        x = selector @ self.wte.weight + self.wpe.weight[:length]
        for block in self.h:
            x = block(x, future)
        return F.linear(self.ln_f(x), self.wte.weight)


def sample_batch():
    return torch.arange(16, dtype=torch.int32).reshape(2, 8)


def program(device, load_weights=None, load_batch=sample_batch, model=None, *, model_factory=GPT2):
    model = model_factory().eval() if model is None else model
    weights = device("P1")(model.state_dict if load_weights is None else load_weights)()
    token_ids = device("P2")(load_batch)()
    return device("SPU")(model)(weights, token_ids)


def load_weights(path, *, model_factory=GPT2):
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Accept GPT2Model and GPT2LMHeadModel state dicts. Both use Conv1D's
    # [in, out] layout for the four projections in each transformer block.
    with torch.device("meta"):
        expected = model_factory().state_dict()
    weights = {}
    for name, spec in expected.items():
        key = f"transformer.{name}" if f"transformer.{name}" in state else name
        tensor = state[key]
        if name.endswith(("c_attn.weight", "c_proj.weight", "c_fc.weight")):
            tensor = tensor.T
        if tensor.shape != spec.shape:
            raise ValueError(f"{key}: expected converted shape {tuple(spec.shape)}, "
                             f"got {tuple(tensor.shape)}")
        weights[name] = tensor.detach().float().contiguous().numpy()
    return weights


def load_batch(path):
    ids = np.load(path, allow_pickle=False)
    if ids.ndim != 2 or ids.shape[0] == 0 or not 1 <= ids.shape[1] <= 1024:
        raise ValueError("expected a nonempty [batch, sequence] array, sequence <= 1024")
    if ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= 50257:
        raise ValueError("expected integer GPT-2 token IDs in [0, 50257)")
    return ids.astype(np.int32, copy=False)


def main(description, model_factory):
    import cloudpickle
    from spu.utils import distributed as ppd

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="3pc.json", help="SPU cluster config on the driver")
    parser.add_argument("--weights", required=True, help="matching GPT-2 PyTorch checkpoint on P1")
    parser.add_argument("--tokens", required=True, help="token ID batch (.npy) on P2")
    parser.add_argument("--output", required=True, help="output logits (.npy) on P2")
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)
    devices = config["devices"]
    spu = devices["SPU"]["config"]
    parties = set(spu["node_ids"])
    owners = {devices[name]["config"]["node_id"] for name in ("P1", "P2")}
    if (spu["runtime_config"]["protocol"] != "ABY3" or len(spu["node_ids"]) != 3
            or len(parties) != 3 or len(owners) != 2 or not owners <= parties):
        raise ValueError("expected three ABY3 parties including distinct P1 and P2 owners")
    # Send the shared model and loaders by value so SPU nodes can import
    # them from the payload without the project's src directory on sys.path.
    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    ppd.init(config["nodes"], devices, framework=ppd.Framework.EXP_TORCH)
    checkpoint = partial(load_weights, args.weights, model_factory=model_factory)
    secret_logits = program(ppd.device, checkpoint, partial(load_batch, args.tokens),
                            model_factory=model_factory)
    ppd.device("P2")(np.save)(args.output, secret_logits)
