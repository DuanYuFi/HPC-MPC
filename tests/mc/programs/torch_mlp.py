import torch
from torch import nn

with torch.random.fork_rng(devices=[]):
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2)).eval()


def sample():
    return torch.arange(12, dtype=torch.float32).reshape(3, 4) / 4 - 1


def program(device):
    weights = device("P1")(model.state_dict)()
    x = device("P2")(sample)()
    return device("SPU")(model)(weights, x)
