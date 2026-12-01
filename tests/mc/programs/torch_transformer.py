import torch
from torch import nn


class TinyEncoderBlock(nn.Module):
    """Single-head Transformer encoder over four 8-dimensional token embeddings."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(8, 8)
        self.key = nn.Linear(8, 8)
        self.value = nn.Linear(8, 8)
        self.output = nn.Linear(8, 8)
        self.norm1 = nn.LayerNorm(8)
        self.norm2 = nn.LayerNorm(8)
        self.ffn = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8))

    def forward(self, x):
        scores = self.query(x) @ self.key(x).T * (8 ** -0.5)
        context = scores.softmax(dim=-1) @ self.value(x)
        x = self.norm1(x + self.output(context))
        return self.norm2(x + self.ffn(x))


with torch.random.fork_rng(devices=[]):
    torch.manual_seed(17)
    model = TinyEncoderBlock().eval()


def sample():
    return torch.arange(32, dtype=torch.float32).reshape(4, 8).sin()


def program(device):
    weights = device("P1")(model.state_dict)()
    x = device("P2")(sample)()
    return device("SPU")(model)(weights, x)
