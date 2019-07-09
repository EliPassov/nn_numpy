import unittest
from time import time

import numpy as np
import torch

from NN.pooling import Maxpool, GlobalAveragePool
from Test.test_utils import GenericNumpyVsPtorchTester

class TestMaxpool(GenericNumpyVsPtorchTester):
    def __init__(self, methodName):
        super(TestMaxpool, self).__init__(methodName, is_3d_input=True, torch_delta_getter=None)

    def get_ops_and_output_shape(self, input_shape, **kwargs):
        batch, h, w, filters =  input_shape
        kernel, stride, padding = kwargs['kernel'], kwargs['stride'], kwargs.get('padding', 0)
        maxpool_torch = torch.nn.MaxPool2d(kernel, stride, padding)
        maxpool_numpy = Maxpool(kernel, stride)
        output_shape = (batch, (h - kernel + 2 * padding) // stride + 1, (w - kernel + 2 * padding) // stride + 1, filters)
        return maxpool_torch, maxpool_numpy, output_shape

    def test_basic(self):
        self.check_numpy_vs_pytorch(input_shape = (1, 10, 10, 1), stride =2, kernel=2)

    def test_filters(self):
        self.check_numpy_vs_pytorch(input_shape = (1, 10, 10, 3), stride =2, kernel=2)

    def test_batches(self):
        self.check_numpy_vs_pytorch(input_shape = (4, 10, 10, 1), stride =2, kernel=2)

    def test_all(self):
        self.check_numpy_vs_pytorch(input_shape = (4, 10, 10, 3), stride =2, kernel=2)


class TestGlobalAveragePool(GenericNumpyVsPtorchTester):
    def __init__(self, methodName):
        super(TestGlobalAveragePool, self).__init__(methodName, is_3d_input=True, torch_delta_getter=None)

    def get_ops_and_output_shape(self, input_shape, **kwargs):
        batch, h, w, filters =  input_shape
        gap_torch = torch.nn.AvgPool2d((h,w), (h,w))
        gap_numpy = GlobalAveragePool()
        output_shape = (batch, 1, 1, filters)
        return gap_torch, gap_numpy, output_shape

    def test_basic(self):
        self.check_numpy_vs_pytorch(input_shape = (1, 10, 10, 1), stride =2, kernel=2)

    def test_filters(self):
        self.check_numpy_vs_pytorch(input_shape = (1, 10, 10, 3), stride =2, kernel=2)

    def test_batches(self):
        self.check_numpy_vs_pytorch(input_shape = (4, 10, 10, 1), stride =2, kernel=2)

    def test_all(self):
        self.check_numpy_vs_pytorch(input_shape = (4, 10, 10, 3), stride =2, kernel=2)