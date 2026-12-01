"""Run one GPT-2 Large forward pass with private weights on P1 and tokens on P2."""
from functools import partial

from gpt2_model import GPT2, main, program as compile_gpt2

model_factory = partial(GPT2, width=1280, heads=20, layers=36)
program = partial(compile_gpt2, model_factory=model_factory)


if __name__ == "__main__":
    main(__doc__, model_factory)
