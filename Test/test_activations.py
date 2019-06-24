import unittest
import math

import numpy as np

from NN.activations import Softmax


def get_random_2d_tensor():
    return np.random.rand(2,5)


def get_max(v):
    max_val = -np.inf
    ind = -1
    for i in range(len(v)):
        if v[i]> max_val:
            ind = i
            max_val = v[i]
    return max_val, ind


class TestSoftmax(unittest.TestCase):
    def test_forward(self):
        t = get_random_2d_tensor()
        s = Softmax()
        res1 = s.forward(t)
        res2 = np.zeros_like(t)

        for b in range(t.shape[0]):
            v = t[b].copy()
            max_val = v.max()
            v = v - max_val
            v = np.exp(v)
            sum = v.sum()
            v = v/sum
            res2[b] = v

        np.testing.assert_array_almost_equal(res1, res2, 10)

    def test_backward(self):
        chain = get_random_2d_tensor()
        s = Softmax()
        X = get_random_2d_tensor()
        y = s.forward(X)

        res1 = s.backward_chain(X, y, chain)
        res2 = np.zeros_like(chain)

        for b in range(chain.shape[0]):
            yb = y[b].copy()
            l = len(yb)
            d = np.zeros((l, l))
            for i in range(l):
                for j in range(l):
                    if i == j:
                        d[i, j] = yb[i]-yb[i] * yb[j]
                    else:
                        d[i,j] = -yb[i] * yb[j]
                    d[i,j] = d[i,j] * chain[b,j]
                    res2[b,i] += d[i,j]

        np.testing.assert_array_almost_equal(res1, res2, 10)


if __name__ == '__main__':
    TestSoftmax().test_backward()