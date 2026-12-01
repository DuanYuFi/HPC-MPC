"""Compile one GPT-2 Small request from prompt through ten greedy steps."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from gpt2_model import GPT2, program as gpt2_program


class Generate(GPT2):
    def forward(self, token_ids):
        for _ in range(10):
            logits = super().forward(token_ids)
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            token_ids = torch.cat((token_ids, next_id.to(torch.int32)), dim=1)
        # Return the generated sequence and final forward's full logits in the
        # plan's single FP32 output. Every GPT-2 token ID is exact in FP32.
        return torch.cat((token_ids.float().flatten(), logits.flatten()))


def program(device):
    return gpt2_program(device, load_batch=lambda: torch.zeros((1, 7), dtype=torch.int32),
                        model=Generate().eval())
