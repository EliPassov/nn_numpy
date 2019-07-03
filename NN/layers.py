from warnings import warn

import numpy as np
# from scipy.signal import convolve2d

from .initializations import normal_dist_initialization, xavier_initialization
from .utils import extend_and_repeat_axis
from .base import MultiplicativeWeightsLayer, AddativeWeightsLayer, StaticLayer

from conv_cython import conv_forward, conv_backward, conv_delta, conv_backward_delta_combined


class Bias(AddativeWeightsLayer):
    def init_weights(self, size):
        self.w = np.zeros(size, dtype=np.float32)

    def forward(self, X):
        assert X.shape[-1:] == self.w.shape
        return X + self.w
        # return X+extend_and_repeat_axis(self.w, X.shape[0], 0)

    def backward_chain(self, X, y, chain):
        return chain.copy()

    def delta(self, X, chain):
        res = chain.copy()
        while len(res.shape) > 2:
            res = res.mean(-2)
        return res


class FullyConnected(MultiplicativeWeightsLayer):
    def __init__(self, size, w=None):
        assert len(size) == 2
        super(FullyConnected, self).__init__(size, w)

    def init_weights(self, size):
        self.w = normal_dist_initialization(size)

    def forward(self, X):
        assert len(X.shape) == 2
        batch, n_in = X.shape
        w_in, w_out = self.w.shape
        assert w_in == n_in
        res = np.zeros((batch, w_out), dtype=np.float32)

        for b in range(batch):
            res[b] = self.w.transpose().dot(X[b])

        return res

    def backward_chain(self, X, y, chain):
        return np.tensordot(chain, self.w , axes=(-1, -1))

    def delta(self, X, chain):
        """ X is the 1d average input """

        # This is quicker then any of the variants below which are roughly the same, and this is sad since for is used.
        # Also this is the bulk of run time
        res = np.zeros((X.shape[0], X.shape[1], chain.shape[1]), dtype=np.float32)
        for b in range(X.shape[0]):
            res[b] = np.dot(X[b].reshape(-1,1) , chain[b].reshape(1,-1))

        # res = X.reshape(X.shape[0], X.shape[1],1)*chain.reshape(chain.shape[0],1,chain.shape[1])

        # res = extend_and_repeat_axis(X,chain.shape[-1],-1)*extend_and_repeat_axis(chain,X.shape[-1], -2)
        # res = np.tile(X, (chain.shape[-1],1,1)).transpose(1,2,0) * np.tile(chain, (X.shape[-1],1,1)).transpose(1,0,2)
        # res = X.reshape(X.shape[0],X.shape[1],1).repeat(chain.shape[-1],-1) * chain.reshape(chain.shape[0], 1, chain.shape[1]).repeat(X.shape[-1],1)

        if self.regularizations is not None:
            for regularization in self.regularizations:
                res += regularization.backward_delta_weight(self.w)
        return res


class FlattenLayer(StaticLayer):
    def forward(self, X):
        return X.reshape(X.shape[0], -1)

    def backward_chain(self, X, y, chain):
        return chain.reshape(X.shape)


class Convolutional(MultiplicativeWeightsLayer):
    # def __init__(self, w=None, input_depth=None, conv_size=None, conv_depth=None):
    #     if w is None:
    #         if input_depth is None or conv_size is None or conv_depth is None:
    #             raise ValueError('Must provide dimensions if w is not provided')
    #         else:
    #             w = normal_dist_initialization((input_depth, conv_size, conv_size, conv_depth))
    #     self.w = w

    def __init__(self, in_filters, out_filters, kernel, stride=1, padding=0, w=None, use_combined=True):
        if padding > 0 and kernel // 2 != padding:
            warn('Padding is neither zero nor compatible with kernel size')
        self.stride = stride
        self.padding = padding
        self.use_combined = use_combined
        self.delta_cache = None

        # assert len(size.shape) == 3
        size = (out_filters, kernel, kernel, in_filters)
        super(Convolutional, self).__init__(size, w)

    def init_weights(self, size):
        self.w = xavier_initialization(size)

    def forward(self, X):
        return self.forward_cython(X)

    def backward_chain(self, X, y, chain):
        return self.backward_chain_cython(X, y, chain)

    def delta(self, X, chain):
        return self.delta_cython(X, chain)

    def forward_manual_one_by_one(self, X):
        assert len(X.shape) == 4
        assert len(self.w.shape) == 4
        batch, m, n, depth_x = X.shape
        depth_conv, conv_size, _, dd = self.w.shape
        assert dd == depth_x
        res = np.zeros((batch, m - conv_size, n - conv_size, depth_conv))
        for b in range(batch):
            for i in range(m - conv_size):
                for j in range(n - conv_size):
                    for d_conv in range(depth_conv):
                        conv_res = 0
                        for d in range(depth_x):
                            for k in range(conv_size):
                                for l in range(conv_size):
                                    conv_res += self.w[d_conv, conv_size - 1 - k, conv_size - 1 - l, d] * X[b, i + k, j + l, d]
                        res[b, i, j, d_conv] = conv_res

    def forward_using_scipy(self, X):
        raise NotImplementedError('ignore this for now')

        # assert len(X.shape) == 4
        # assert len(self.w.shape) == 4
        # batch, m, n, depth_x = X.shape
        # depth_conv, conv_size, _, dd = self.w.shape
        # assert dd == depth_x
        # res = np.zeros((batch, m - conv_size, n - conv_size, depth_conv))
        # for b in range(batch):
        #     for d_conv in range(depth_conv):
        #         for d in range(depth_x):
        #             res[b, depth_conv] += convolve2d(self.w[d_conv, :, :, d], X[b, :, :, d])

    def forward_numpy(self, X):
        assert len(X.shape) == 4
        assert len(self.w.shape) == 4
        if self.padding > 0:
            X = np.pad(X, ((0,0), (self.padding,self.padding), (self.padding,self.padding), (0,0)), 'constant')
        batch, m, n, filters = X.shape
        out_filters, kernel, _, in_filters = self.w.shape
        assert in_filters == filters
        res = np.zeros((batch, (m - kernel) // self.stride + 1, (n - kernel) // self.stride + 1, out_filters))
        for b in range(batch):
            for i in range(res.shape[1]):
                for j in range(res.shape[2]):
                    res[b, i ,j, :] = np.tensordot(self.w, X[b, i*self.stride: i*self.stride + kernel, j*self.stride: j*self.stride+kernel,:], axes=(1,2,3))

                    # for k in range(res.shape[3]):
                        # res[b, i, j, k] = np.sum(
                        #     self.w[k, :, :, :] * X[b, i:i + kernel, j:j + kernel, :])

    def backward_chain_numpy(self, X, y, chain):
        batch, m, n, filters = X.shape
        out_filters, kernel, _, in_filters = self.w.shape

        res = np.zeros_like(X)

        inverted_weights = np.flip(np.flip(self.w, 1), 2)

        for b in range(batch):
            for i in range(m):
                for j in range(n):
                    # for chain derivative: the matrix needs to be completely transposed (both axes) hence 2 flips
                    # when we have stride the steps are in inverse to the stride
                    # Weights: Picked up according to stride
                    res[b, i, j, :] = np.tensordot(inverted_weights[:, i % self.stride::self.stride,j % self.stride::self.stride, :],
                                                   chain[b, max(i + self.padding - (kernel - 1) // 2, 0) // self.stride: (i +self.padding + (kernel - 1) // 2) // self.stride,
                                                   max(j + self.padding - (kernel - 1) // 2, 0) // self.stride: (j + self.padding + (kernel - 1) // 2) // self.stride, :], axes=(1, 2, 3))

        return res

    def delta_numpy(self, X, chain):
        """ X is the 1d average input """
        batch = X.shape[0]
        res = np.zeros_like((batch, ) + self.w.shape)
        out_filters, kernel, _, in_filters = self.w.shape
        for b in range(batch):
            for i in range(kernel):
                for j in range(kernel):
                    res[b, :, i, j ,:] = np.dot( chain[b, :, :, :],
                                         X[b, max(i - self.padding ,0): min(-(kernel - 1 - i - self.padding), -1):self.stride,
                                         max(j - self.padding, 0): min(-(kernel - 1 - j - self.padding), -1):self.stride, :])

        if self.regularizations is not None:
            for regularization in self.regularizations:
                res += regularization.backward_delta_weight(self.w)
        return res

    def forward_cython(self, X):
        return np.array(conv_forward(X, self.w, self.stride, self.padding))

    def backward_chain_cython(self, X, y, chain):
        if self.use_combined:
            backward_chain, delta = conv_backward_delta_combined(X, self.w, chain, self.stride, self.padding)
            self.delta_cache = np.array(delta)
            return np.array(backward_chain)
        else:
            return np.array(conv_backward(X, self.w, chain, self.stride, self.padding))

    def delta_cython(self, X, chain):
        if self.use_combined:
            res = self.delta_cache
        else:
            res = np.array(conv_delta(X, self.w, chain, self.stride, self.padding))

        if self.regularizations is not None:
            for regularization in self.regularizations:
                res += regularization.backward_delta_weight(self.w)
        return res
