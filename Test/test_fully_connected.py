import unittest
from time import time

import numpy as np
import torch

from NN.layers import FullyConnected
from Test.test_utils import GenericNumpyVsPtorchTester

class TestFullyConnected(GenericNumpyVsPtorchTester):
    def __init__(self, methodName):
        super(TestFullyConnected, self).__init__(methodName, is_3d_input=False, torch_delta_getter=lambda x: x.weight.grad.permute(1, 0))

    def get_ops_and_output_shape(self, input_shape, **kwargs):
        batch, in_filters =  input_shape
        out_filters = kwargs['out_filters']
        fc_torch = torch.nn.Linear(in_filters, out_filters, bias=False)
        weights = fc_torch.weight.data.permute(1, 0).numpy()
        fc_numpy = FullyConnected((in_filters, out_filters), weights)
        output_shape = (batch, out_filters)
        return fc_torch, fc_numpy, output_shape

    def test_basic(self):
        self.check_numpy_vs_pytorch(input_shape = (1, 10), out_filters=20)

    def test_batches(self):
        self.check_numpy_vs_pytorch(input_shape = (8, 10), out_filters=20)
