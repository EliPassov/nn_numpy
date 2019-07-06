import numpy as np
from NN.base import StaticLayer


class Maxpool(StaticLayer):
    def __init__(self, kernel=2, stride=2, pad=0, use_manual_forward=False):
        if stride!=kernel:
            raise NotImplementedError("Stride different from kernel is not supported")
        if pad != 0:
            raise NotImplementedError("Padding is not fully tested")
        self.kernel = kernel
        self.stride = stride
        self.pad = pad
        self.backward_indices = None
        self.forward_algo = self._no_pixel_reuse_forward if self.kernel == self.stride else self._manual_forward
        if use_manual_forward:
            self.forward_algo = self._manual_forward

    def _result_vec(self, X):
        result_size = X.shape
        result_size[-2] = (result_size[-2] + self.pad * 2 - (self.kernel - self.stride)) // self.stride
        result_size[-1] = (result_size[-1] + self.pad * 2 - (self.kernel - self.stride)) // self.stride
        result = np.zeros(result_size)
        return result

    def _manual_forward(self, X):
        result = self._result_vec(X)
        self.backward_indices = result.copy()
        reshaped_result = result.reshape(-1, result.shape[-2], result.shape[-1])
        reshaped = X.reshape(-1, X.shape[-2], X.shape[-1])
        for i in range(result.shape[0]):
            for j in range(result.shape[1]):
                for k in range(result.shape[2]):
                    max_array = reshaped[i, j*self.stride-self.pad:j*self.stride+self.kernel-self.pad, k*self.stride-self.pad:k*self.stride+self.kernel-self.pad]
                    reshaped_result[i,j,k] = max_array.max()
                    self.backward_indices[i,j,k] = max_array.argmax()
        self.backward_indices.reshape(result.shape)
        return reshaped_result.reshape(result.shape)

    def _no_pixel_reuse_forward(self, X):
        new_shape = list(X.shape)
        # expand b,x_in,y_in,c to b,x,k,y,k,c
        new_shape = [new_shape[0], new_shape[1] // self.stride , self.stride, new_shape[2] // self.stride, self.stride, new_shape[3]]
        res = X.reshape(new_shape)
        # transpose and reshape to b,x,y,k X k,c
        transpose_axes = list(range(len(new_shape)))
        transpose_axes[2], transpose_axes[3] = transpose_axes[3], transpose_axes[2]
        new_shape[2], new_shape[3] = new_shape[3], new_shape[2]
        res = res.transpose(tuple(transpose_axes))
        res = res.reshape(tuple(new_shape[:-3]) + (-1,new_shape[-1]))
        # find argmax on kernel x kernel axis and store flattened
        self.backward_indices = res.argmax(-2)
        return res.max(-2)

    def forward(self, X):
        if X.shape[1] % self.kernel > 0 or X.shape[2] % self.kernel > 0:
            raise NotImplementedError("Tensor shape not dividable by kernel is not supported")
        return self.forward_algo(X)

    def backward_chain(self, X, y, chain):
        # create indices as flattened dimension + two kernel axes and set index according to stored positions
        indices = np.zeros((self.backward_indices.size, ) + (self.kernel*self.kernel,), dtype=np.float32)
        indices[np.arange(self.backward_indices.size), self.backward_indices.reshape(-1)] = 1
        # reshape and transpose channels axis to last (flat,k,k ==> b,x,y,k,k,c)
        transpose_filters_axes = list(range(len(chain.shape) + 2))
        transpose_filters_axes[-3], transpose_filters_axes[-2], transpose_filters_axes[-1] = \
            transpose_filters_axes[-2], transpose_filters_axes[-1], transpose_filters_axes[-3]
        indices = indices.reshape(chain.shape + (self.kernel, self.kernel,)).transpose(transpose_filters_axes)
        # replicate chain on kernel x kernel axes after adding them and do the same transpose (b,x,y,c ==> b,x,y,k,k,c)
        reshaped_chain = chain.repeat(self.kernel * self.kernel).reshape(chain.shape + (self.kernel , self.kernel))
        reshaped_chain = reshaped_chain.transpose(transpose_filters_axes)
        # apply backprop
        result = reshaped_chain * indices

        # fold kernel x kernel axes to input axes b,x,y,k,k,c ==> b,x,k,y,k,c ==> k,x_in,y_in,c
        transpose_axes = list(range(len(chain.shape)+2))
        transpose_axes[2], transpose_axes[3] = transpose_axes[3], transpose_axes[2]

        result = result.transpose(transpose_axes).reshape(X.shape)
        return result


class GlobalAveragePool(StaticLayer):
    def forward(self, X):
        for i in range(1, len(X.shape) - 1):
            X = X.mean(i, keepdims=True)
        return X

    def backward_chain(self, X, y, chain):
        return np.tile(chain, (1,) +  tuple(X.shape[1:-1]) + (1,)) / (X.size // (X.shape[0] * X.shape[-1]))


if __name__ == '__main__':
    mp = Maxpool(2,2,0)
    gap = GlobalAveragePool()

    input = np.array([[[1,2,5,6],[3,4,7,8]],[[7,8,9,10],[5,6,11,12]]])
    input = np.expand_dims(input, -1)

    print(mp.forward(input))
    print(mp.backward_chain(input, None, np.array([[[1,3]],[[2,4]]])))

    # gap_input = np.expand_dims(input, 0)
    gap_input = np.tile(input,(1,1,1,4))
    print(gap.forward(gap_input))
    print(gap.backward_chain(gap_input, None, np.array([[[[1,1,1,1]]]])))
