"""One GPT-2 Small block with the complete embedding table, final norm, and LM head."""
from functools import partial

from gpt2_model import GPT2, program as gpt2_program

model_factory = partial(GPT2, width=768, heads=12, layers=1)
program = partial(gpt2_program, model_factory=model_factory)
