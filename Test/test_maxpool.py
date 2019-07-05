import unittest
from time import time

import numpy as np
import torch

from NN.pooling import Maxpool

class TestMaxpool(unittest.TestCase):
    def check_maxpool(self, batch, h, w, filters, kernel, stride, padding=0):
        input_shape = (batch, h, w, filters)
        output_shape = (batch, (h - kernel + 2 * padding) // stride + 1, (w - kernel + 2 * padding) // stride + 1, filters)

        maxpool_torch = torch.nn.MaxPool2d(kernel, stride, padding)
        maxpool_nn = Maxpool(kernel, stride)

        input_random = torch.randn(input_shape, requires_grad=True)
        torch_input_random = input_random.permute(0, 3, 1, 2)
        input_random = input_random.detach().numpy()

        chain_output_random = torch.randn(output_shape)
        torch_chain_output_random = chain_output_random.permute(0, 3, 1, 2)
        chain_output_random = chain_output_random.numpy()

        torch_result_random = maxpool_torch(torch_input_random)
        torch_input_random.retain_grad()
        torch_result_random.backward(torch_chain_output_random)
        torch_result_random = torch_result_random.permute(0, 2, 3, 1).detach().numpy()
        torch_backward_random = torch_input_random.grad.permute(0, 2, 3, 1).detach().numpy()

        numpy_result_random = maxpool_nn.forward(input_random)
        numpy_backward_random = maxpool_nn.backward_chain(input_random, numpy_result_random, chain_output_random)

        np.testing.assert_array_almost_equal(numpy_result_random,  torch_result_random ,5)
        np.testing.assert_array_almost_equal(numpy_backward_random, torch_backward_random, 5)

    def test_basic(self):
        self.check_maxpool(1, 10, 10, 1, 2, 2)

    def test_filters(self):
        self.check_maxpool(1, 10, 10, 3, 2, 2)

    def test_batches(self):
        self.check_maxpool(4, 10, 10, 1, 2, 2)

    def test_all(self):
        self.check_maxpool(4, 10, 10, 3, 2, 2)
