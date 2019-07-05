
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

    def set_optimizer(self, optimizer_class):
        self.optimizer = optimizer_class(self.size)

    def init_weights(self, size):
        raise NotImplementedError()

    def delta(self, X, chain):
        """ calculate weights gradient"""
        raise NotImplementedError()

    def calc_date_and_update(self, X, chain, lr):
        """ calculate weights gradient and update weights"""
        delta = self.delta(X, chain)
        # average gradient on batch
        delta = delta.mean(0)
        weights_update = self.optimizer(delta, lr)
        self.w += weights_update


class AddativeWeightsLayer(WeightsLayer):
    pass


class MultiplicativeWeightsLayer(WeightsLayer):
    def __init__(self, size, w=None):
        super(MultiplicativeWeightsLayer, self).__init__(size, w)
        self.regularizations = None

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
