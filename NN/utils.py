import numpy as np


def flatten_tensor(X):
    shape = X.shape
    b = shape[0]
    dims = shape[1:]
    mult = 1
    for d in dims:
        mult *= d

    return X.reshape(b, mult)


def extend_and_repeat_axis(X, times, axis):
    return np.repeat(np.expand_dims(X, axis), times, axis=axis)


def unflatten_tensor(X):
    assert len(X.shape)==2
    b,n=X.shape
    return X.reshape(b,n,1,1)
