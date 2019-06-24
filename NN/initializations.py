import numpy as np


def zero_initialization(size):
    return np.zeros(size)


def normal_dist_initialization(size, mu=0, sigma=0.1):
    return np.random.normal(mu, sigma, size=size)


def xavier_initialization(size):
    return np.random.randn(size) * np.sqrt(2 / (size[0] + size[1]))