import unittest
from time import time

import numpy as np
import torch

from Test.test_utils import GenericNumpyVsPtorchTester
from NN.losses import SoftmaxCrossEntropy


class TestSoftmaxCrossEntropy(GenericNumpyVsPtorchTester):
    def __init__(self, methodName):
        super(TestSoftmaxCrossEntropy, self).__init__(methodName, is_3d_input=False, is_loss=True)

    def get_random_gt(self, shape):
        torch_gt_random = torch.LongTensor(shape[0]).random_(0, shape[1])
        numpy_indices = torch_gt_random.detach().numpy()
        gt_random = np.zeros(shape, dtype=int)
        gt_random[np.arange(shape[0]), numpy_indices] = 1
        return gt_random, torch_gt_random

    def get_ops_and_output_shape(self, input_shape, **kwargs):
        op_torch = torch.nn.CrossEntropyLoss(reduction='sum')
        op_numpy = SoftmaxCrossEntropy()
        output_shape = input_shape
        return op_torch, op_numpy, output_shape

    def test_basic(self):
        self.check_numpy_vs_pytorch(input_shape = (1, 10))

    def test_batches(self):
        self.check_numpy_vs_pytorch(input_shape = (4, 10))
