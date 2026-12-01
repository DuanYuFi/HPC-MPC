import torch
from torch import nn

with torch.random.fork_rng(devices=[]):
    torch.manual_seed(11)
    model = nn.Sequential(
        nn.Conv2d(1, 2, kernel_size=3), nn.ReLU(), nn.Flatten(), nn.Linear(8, 3)
    ).eval()


def sample():
    return torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4) / 8 - 1


def program(device):
    weights = device("P1")(model.state_dict)()
    x = device("P2")(sample)()
    return device("SPU")(model)(weights, x)
