"""Exercise the same argmax reducer with exact ties at the protocol input."""
import torch


class Argmax(torch.nn.Module):
    def forward(self, logits):
        return logits.argmax(dim=1)


def program(device):
    logits = device("P2")(lambda: torch.zeros((128, 10), dtype=torch.float32))()
    return device("SPU")(Argmax().eval())({}, logits)
