import numpy as np

FRAMEWORK = "jax"
X = np.array([-3, 0, 2, 4], dtype=np.int32)
Y = np.array([2, -1, 5, -2], dtype=np.int32)


def multiply_add(x, y):
    return x * y + x


def program(device):
    x = device("P1")(lambda: X)()
    y = device("P2")(lambda: Y)()
    return device("SPU")(multiply_add)(x, y)
