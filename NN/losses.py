import numpy as np
from .utils import flatten_tensor, extend_and_repeat_axis
from .base import LossLayer


class L1Error(LossLayer):
    def forward(self, X, ground_truth):
        shape = X.shape
        assert shape[1] == ground_truth.shape[1]

        losses = (np.abs(flatten_tensor(ground_truth) - flatten_tensor(X))).sum(axis=1)
        return losses.sum() / len(losses)

    def backward_chain(self, X, ground_truth):
        res = np.ones_like(X) / float(X.shape[0])
        res[X<ground_truth] *= -1
        return res


class L2Error(LossLayer):
    def forward(self, X, ground_truth):
        shape = X.shape
        assert shape == ground_truth.shape

        return 0.5 * ((flatten_tensor(ground_truth) - flatten_tensor(X)) ** 2).mean(axis=1)

    def backward_chain(self, X, ground_truth):
        return (X - ground_truth)


# VERY_LARGE_NUMBER = 1e4
EPSILON = 1e-10


class CrossEntropy2Vals(LossLayer):
    def forward(self, X, ground_truth):
        shape = X.shape
        assert shape == ground_truth.shape
        left = ground_truth * np.log(X + EPSILON)
        # left[ground_truth == 0] = 0
        right = (1 - ground_truth) * np.log(1 - X + EPSILON)
        # right[ground_truth == 1] = 0

        res = -left - right
        # res[res == np.inf] = VERY_LARGE_NUMBER

        return res.mean()

    def backward_chain(self, X, ground_truth):
        # return (X-ground_truth).mean(axis=0)
        # res = ((np.divide(X -ground_truth, (X + EPSILON) * (1 - X + EPSILON))) / float(X.shape[1]))
        res = (- ground_truth / (X + EPSILON) - (1 - ground_truth) / (1 - X + EPSILON)) / float(X.shape[1])
        # res[res == np.inf] = VERY_LARGE_NUMBER
        # res[res == -np.inf] = -VERY_LARGE_NUMBER
        return res


class SoftmaxCrossEntropy(LossLayer):
    def __init__(self):
        super(SoftmaxCrossEntropy, self).__init__()
        self.softmax_result_cache = None

    def forward(self, X, ground_truth):
        # Softmax
        assert len(X.shape) == 2
        # Subtract maximum value prior to applying exponent for numeric stability
        e = np.exp(X - extend_and_repeat_axis(X.max(axis=1), X.shape[1], 1))
        sum = extend_and_repeat_axis(e.sum(axis=1), X.shape[1], 1)
        res =  np.divide(e, sum)
        self.softmax_result_cache = res
        # Cross entropy
        shape = res.shape
        assert shape == ground_truth.shape
        return -(ground_truth * np.log(res + EPSILON)).sum(1)

    def backward_chain(self, X, ground_truth):
        return self.softmax_result_cache - ground_truth


class CrossEntropy(LossLayer):
    def forward(self, X, ground_truth):
        shape = X.shape
        assert shape == ground_truth.shape
        return -(ground_truth * np.log(X + EPSILON)).mean(1)

    def backward_chain(self, X, ground_truth):
        return -(ground_truth / (X + EPSILON))
