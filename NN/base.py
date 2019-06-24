import numpy as np


class Layer(object):
    def forward(self, X):
        """ result of forward propagation"""
        raise NotImplementedError()

    def backward_chain(self, X, y, chain):
        """ multiply chain by result for backward propagation"""
        raise NotImplementedError()

class WeightsLayer(Layer):
    def __init__(self, size, w=None):
        self.size = size
        if w is not None:
            self.w = w
        else:
            self.init_weights(size)

    def init_weights(self, size):
        raise NotImplementedError()

    def delta(self, X, chain):
        """ update weights"""
        raise NotImplementedError()

    def update(self, delta):
        """ update weights"""
        self.w += delta


class AddativeWeightsLayer(WeightsLayer):
    pass


class MultiplicativeWeightsLayer(WeightsLayer):
    def set_regularizations(self, regularizations):
        self.regularizations = regularizations


class StaticLayer(Layer):
    pass


class LossLayer:
    def forward(self, X, ground_truth):
        raise NotImplementedError()

    def backward_chain(self, X, ground_truth):
        """ backward propagation chain starts here"""
        raise NotImplementedError()
