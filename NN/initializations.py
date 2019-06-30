import numpy as np


def zero_initialization(size):
    return np.zeros(size, dtype=np.float32)


def normal_dist_initialization(size, mu=0, sigma=0.1):
    return np.random.normal(mu, sigma, size=size).astype(np.float32)


def xavier_initialization(size):
    return np.random.randn(*size).astype(np.float32) * np.sqrt(2 / (size[1] * size[2] * (size[0] + size[3])))