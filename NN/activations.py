import numpy as np

from .base import StaticLayer
from .utils import extend_and_repeat_axis

epsilon = 1e-5


class Relu(StaticLayer):
    def forward(self, X):
        res = X.copy()
        res[res < 0] = 0.0
        return res

    def backward_chain(self, X, y, chain):
        res = chain.copy()
        res[X < 0] = 0.0
        return res


class LRelu(StaticLayer):
    def __init__(self, lambd=0.01):
        self.lambd = lambd

    def forward(self, X):
        res = X.copy()
        res[res < 0] *= self.lambd
        return res

    def backward_chain(self, X, y, chain):
        res = chain.copy()
        res[X < 0] *= self.lambd
        return res


class Softmax(StaticLayer):
    def forward(self, X):
        assert len(X.shape) == 2
        # Subtract maximum value prior to applying exponent for numeric stability
        e = np.exp(X - extend_and_repeat_axis(X.max(axis=1), X.shape[1], 1))
        sum = extend_and_repeat_axis(e.sum(axis=1), X.shape[1], 1)
        return np.divide(e, sum)

    def backward_chain(self, X, y, chain):
        # return chain.copy()
        diff_mat = - extend_and_repeat_axis(y, y.shape[-1], -1)  # y's in rows
        diff_mat += np.identity(y.shape[-1])
        diff_mat = extend_and_repeat_axis(y, y.shape[-1], -2) * diff_mat
        # return np.tensordot(chain, diff_mat, axes=((0,1), (0,2)))
        return (extend_and_repeat_axis(chain, chain.shape[-1],-1) * diff_mat).sum(-2)
