import jax.numpy as jnp
import numpy as np

FRAMEWORK = "jax"
X = np.array([[-4, 0, 3], [1, 5, -2]], dtype=np.int32)


def positive_sum(x):
    return jnp.where(x > 0, x, 0).sum(axis=1)


def program(device):
    x = device("P1")(lambda: X)()
    return device("SPU")(positive_sum)(x)
