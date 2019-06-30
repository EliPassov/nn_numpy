import numpy as np
from time import time
cimport numpy as np
cimport cython
from cython.parallel import prange


@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
def conv_forward(float[:,:,:,:] input, float[:,:,:,:] weights, int stride_p, int padding_p):
    cdef Py_ssize_t b, c_in, c_out, i, j, k1, k2
    cdef Py_ssize_t batch = input.shape[0]
    cdef Py_ssize_t width = input.shape[1]
    cdef Py_ssize_t height = input.shape[2]
    cdef Py_ssize_t channel_in = input.shape[3]
    cdef Py_ssize_t channel_out = weights.shape[0]
    cdef Py_ssize_t kernel = weights.shape[2]
    cdef int stride = stride_p
    cdef int padding = padding_p

    cdef Py_ssize_t out_width = (width - kernel + 2 * padding) / stride + 1
    cdef Py_ssize_t out_height = (height - kernel + 2 * padding) / stride + 1

#    t0 = time()

    cdef float[:,:,:,:] padded_input = np.pad(input, ((0,0), (padding, padding), (padding, padding), (0,0)), 'constant')
    cdef float[:,:,:,:] result = np.zeros([batch, out_width, out_height, channel_out], dtype=np.float32)

#    cdef float[:,:,:,:] padded_input_view = padded_input
#    cdef float[:,:,:,:] weights_view = weights
#    cdef float[:,:,:,:] result_view = result

#    t1 = time()
#    print(input.shape, padded_input.shape, weights.shape)
#    print(batch, channel_out, out_width, out_height, channel_in, kernel, kernel)

#    for b in range(batch):
    for b in prange(batch, nogil=True):
        for c_out in range(channel_out):
            for i in range(out_width):
                for j in range(out_height):
                    for c_in in range(channel_in):
                        for k1 in range(kernel):
                            for k2 in range(kernel):
#                                print(b, c_out, i, j, c_in, k1, k2)
#                                print(b, i * stride + k1, j * stride + k2, c_in)
#                                print(c_out, k1, k2, c_in)
#                                print(padded_input[b, i * stride + k1, j * stride + k2, c_in], weights[c_out, k1, k2, c_in])
                                result[b, i, j, c_out] += padded_input[b, i * stride + k1, j * stride + k2, c_in] * weights[c_out, k1, k2, c_in]
#                                result_view[b, i, j, c_out] += padded_input[b, i * stride + k1, j * stride + k2, c_in] * weights_view[c_out, k1, k2, c_in]

#    print(batch, c_in, c_out, kernel, stride, t1-t0, time()-t1)

    return result


@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
def conv_backward(float[:,:,:,:] input, float[:,:,:,:] weights, float[:,:,:,:] chain, int stride, int padding):
    cdef int b, c_in, c_out, i, j, k1, k2
    cdef int batch = input.shape[0]
    cdef int width = input.shape[1]
    cdef int height = input.shape[2]
    cdef int channel_in = input.shape[3]
    cdef int channel_out = weights.shape[0]
    cdef int kernel = weights.shape[2]

    cdef int out_width = (width - kernel + 2 * padding) // stride + 1
    cdef int out_height = (height - kernel + 2 * padding) // stride + 1

#    t0 = time()

    cdef float[:,:,:,:] padded_result = np.zeros([batch, width + 2 * padding, height + 2 * padding, channel_in], dtype=np.float32)
#    cdef float32[:,:,:,:] bbb = np.zeros([3,5,7,9], dtype=np.float32)

#    print('AAAAAAAAAAAAAa')
#    print(padded_result.shape, aaa.shape, input.shape)

#    t1 = time()
#    print(input.shape, padded_input.shape, weights.shape)
#    print(batch, channel_out, out_width, out_height, channel_in, kernel, kernel)
#    print(padded_result.shape, len(padded_result.shape), padding, width - padding)

#    for b in range(batch):
    for b in prange(batch, nogil=True):
        for c_out in range(channel_out):
            for i in range(out_width):
                for j in range(out_height):
                    for c_in in range(channel_in):
                        for k1 in range(kernel):
                            for k2 in range(kernel):
                                padded_result[b, i * stride + k1, j * stride + k2, c_in] += chain[b, i, j ,c_out] * weights[c_out, k1, k2, c_in]

#    print(batch, c_in, c_out, kernel, stride, t1-t0, time()-t1)

    if padding == 0:
        return padded_result
    else:
#        print(padded_result.shape, len(padded_result.shape), padding, width - padding)
        return padded_result[:, padding : width + padding, padding: height + padding, :]


@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
def conv_delta(float[:,:,:,:] input, float[:,:,:,:] weights, float[:,:,:,:] chain, int stride, int padding):
    cdef int b, c_in, c_out, i, j, k1, k2
    cdef int batch = input.shape[0]
    cdef int width = input.shape[1]
    cdef int height = input.shape[2]
    cdef int channel_in = input.shape[3]
    cdef int channel_out = weights.shape[0]
    cdef int kernel = weights.shape[2]

    cdef int out_width = (width - kernel + 2 * padding) // stride + 1
    cdef int out_height = (height - kernel + 2 * padding) // stride + 1

#    t0 = time()

    cdef float[:,:,:,:] padded_input = np.pad(input, ((0,0), (padding, padding), (padding, padding), (0,0)), 'constant')
    cdef float[:,:,:,:,:] result = np.zeros((batch, channel_out, kernel, kernel, channel_in), dtype=np.float32)

#    t1 = time()
#    print(input.shape, padded_input.shape, weights.shape)
#    print(batch, channel_out, out_width, out_height, channel_in, kernel, kernel)

#    for b in range(batch):
    for b in prange(batch, nogil=True):
        for c_out in range(channel_out):
            for i in range(out_width):
                for j in range(out_height):
                    for c_in in range(channel_in):
                        for k1 in range(kernel):
                            for k2 in range(kernel):
#                                print('AAAAAAAAAAAAAAAAAAaa')
#                                print(padded_input[b, i * stride + k1, j * stride + k2, c_in], chain[b, i, j ,c_out])
#                                print('AAAAAAAAAAAAAAAAAAaa')
                                result[b, c_out, k1, k2, c_in] += padded_input[b, i * stride + k1, j * stride + k2, c_in] * chain[b, i, j ,c_out]

    return result



@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
def conv_backward_delta_combined(float[:,:,:,:] input, float[:,:,:,:] weights, float[:,:,:,:] chain, int stride, int padding):
    cdef int b, c_in, c_out, i, j, k1, k2
    cdef int batch = input.shape[0]
    cdef int width = input.shape[1]
    cdef int height = input.shape[2]
    cdef int channel_in = input.shape[3]
    cdef int channel_out = weights.shape[0]
    cdef int kernel = weights.shape[2]

    cdef int out_width = (width - kernel + 2 * padding) // stride + 1
    cdef int out_height = (height - kernel + 2 * padding) // stride + 1

    cdef float[:,:,:,:] padded_input = np.pad(input, ((0,0), (padding, padding), (padding, padding), (0,0)), 'constant')

    cdef float[:,:,:,:] padded_backward_result = np.zeros([batch, width + 2 * padding, height + 2 * padding, channel_in], dtype=np.float32)
    cdef float[:,:,:,:,:] delta_result = np.zeros((batch, channel_out, kernel, kernel, channel_in), dtype=np.float32)

#    for b in range(batch):
    for b in prange(batch, nogil=True):
        for c_out in range(channel_out):
            for i in range(out_width):
                for j in range(out_height):
                    for c_in in range(channel_in):
                        for k1 in range(kernel):
                            for k2 in range(kernel):
                                padded_backward_result[b, i * stride + k1, j * stride + k2, c_in] += chain[b, i, j ,c_out] * weights[c_out, k1, k2, c_in]
                                delta_result[b, c_out, k1, k2, c_in] += padded_input[b, i * stride + k1, j * stride + k2, c_in] * chain[b, i, j ,c_out]

    if padding == 0:
        return padded_backward_result, delta_result
    else:
        return padded_backward_result[:, padding : width + padding, padding: height + padding, :], delta_result
