import numpy as np

class SGDAlgo:
    def __init__(self, size):
        self.size = size

    def __call__(self, delta, rate):
        raise NotImplementedError('Base class call')


class VanilaSGD(SGDAlgo):
    def __call__(self, delta, rate):
        return - rate * delta


class MomentumSGD(SGDAlgo):
    def __init__(self, size, momentum):
        super(MomentumSGD, self).__init__(size)
        self.momentum = momentum
        self.prev_delta = np.zeros(self.size, dtype=np.float32)

    def __call__(self, delta, rate):
        self.prev_delta = ((1 - self.momentum) * delta + self.momentum * self.prev_delta)
        return - rate * self.prev_delta
