"""Two independent fixed-point dots with the dimensions of the MNIST MLP."""
import os

import torch
from torch import nn


class SecretMatmul(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight)

    def forward(self, x):
        return torch.mm(x, self.weight)


def example(layer):
    k, n = {"fc1": (784, 128), "fc2": (128, 10)}[layer]
    generator = torch.Generator().manual_seed(41)
    x = torch.randint(-16, 17, (128, k), generator=generator).float() / 1024
    w = torch.randint(-16, 17, (k, n), generator=generator).float() / 1024
    return SecretMatmul(w).eval(), x


def program(device):
    model, x = example(os.environ.get("ABY3_TEST_LAYER", "fc1"))
    weights = device("P1")(model.state_dict)()
    inputs = device("P2")(lambda: x)()
    return device("SPU")(model)(weights, inputs)
