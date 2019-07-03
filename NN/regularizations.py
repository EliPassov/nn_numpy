import numpy as np

from .base import MultiplicativeWeightsLayer, StaticLayer


class WeightRegularization:
    # def __init__(self, net):
    #     self.net=net

    def forward_loss(self, layers):
        raise NotImplementedError()

    def backward_delta_weight(self, w):
        raise NotImplementedError()


class L2WeightRegularization(WeightRegularization):
    def __init__(self, lambda_reg):
        self.lambda_reg=lambda_reg

    def forward_loss(self, layers):
        total_sum=0
        for layer in layers:
            if isinstance(layer, MultiplicativeWeightsLayer):
                total_sum+=(layer.w**2).sum()
        return 0.5 * total_sum * self.lambda_reg

    def backward_delta_weight(self, w):
        return w * self.lambda_reg


class L1WeightRegularization(WeightRegularization):
    def __init__(self, lambda_reg):
        self.lambda_reg=lambda_reg

    def forward_loss(self, layers):
        total_sum=0
        for layer in layers:
            total_sum+=np.abs(layer.w).sum()
        return total_sum * self.lambda_reg

    def backward_delta_weight(self, w):
        delta = np.sign(w) * self.lambda_reg
        return delta


class DropOut(StaticLayer):
    def __init__(self, dropout_rate=0.1):
        self.dropout_rate = dropout_rate
        self.drop_indices = None

    def forward(self, X):
        res = X.copy()
        self.drop_indices = np.ones_like(X)
        self.drop_indices[np.random.uniform(size=X.shape) < self.dropout_rate] = 0
        res = res * self.drop_indices
        return res

    def backward_chain(self, X, y, chain):
        res = chain.copy()
        res = res * self.drop_indices
        return res


if __name__ == '__main__':
    d = DropOut(0.1)

    d.forward(np.random.randn(4,3,5,10))