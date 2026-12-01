import numpy as np

FRAMEWORK = "jax"
X = np.array([[0.5, -1.5, 2], [1, 0.25, -0.5]], dtype=np.float32)
Y = np.array([[2, 0.5], [1, -2], [0.25, 1]], dtype=np.float32)


def matmul(x, y):
    return x @ y


def program(device):
    x = device("P1")(lambda: X)()
    y = device("P2")(lambda: Y)()
    return device("SPU")(matmul)(x, y)
