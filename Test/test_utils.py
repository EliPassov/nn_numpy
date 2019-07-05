import unittest

import numpy as np
import torch

PERMUTE_3D_TO_TORCH = lambda x: x.permute(0, 3, 1, 2)
PERMUTE_3D_TO_NUMPY = lambda x: x.permute(0, 2, 3, 1)


class GenericNumpyVsPtorchTester(unittest.TestCase):
    def __init__(self, methodName, is_3d_input=True, torch_delta_getter=None):
        """
        :param methodName:
        :param torch_delta_getter: the method of how to get the
        """
        super(GenericNumpyVsPtorchTester, self).__init__(methodName)
        self.is_3d_input = is_3d_input
        self.torch_delta_getter = torch_delta_getter

    def to_torch_shape(self, x):
        if self.is_3d_input:
            return x.permute(0, 3 ,1, 2)
        return x

    def torch_to_numpy(self, x):
        if self.is_3d_input:
            x = x.permute(0, 2, 3, 1)
        return x.detach().numpy()


    def get_ops_and_output_shape(self, input_shape, **kwargs):
        """
        Returns the pytorch module, the numpy module and the output shape
        :param input_shape:
        :param kwargs:
        :return:
        """
        return NotImplementedError('Base function !!!')

    def check_numpy_vs_pytorch(self, input_shape, **kwargs):
        op_torch, op_numpy, output_shape = self.get_ops_and_output_shape(input_shape, **kwargs)

        input_random = torch.randn(input_shape, requires_grad=True)
        torch_input_random = self.to_torch_shape(input_random)
        input_random = input_random.detach().numpy()

        chain_output_random = torch.randn(output_shape)
        torch_chain_output_random = self.to_torch_shape(chain_output_random)
        chain_output_random = chain_output_random.numpy()

        torch_result_random = op_torch(torch_input_random)
        torch_input_random.retain_grad()
        torch_result_random.backward(torch_chain_output_random)
        torch_result_random = self.torch_to_numpy(torch_result_random)
        torch_backward_random = self.torch_to_numpy(torch_input_random.grad)

        numpy_result_random = op_numpy.forward(input_random)
        numpy_backward_random = op_numpy.backward_chain(input_random, numpy_result_random, chain_output_random)

        np.testing.assert_array_almost_equal(numpy_result_random, torch_result_random, 5)
        np.testing.assert_array_almost_equal(numpy_backward_random, torch_backward_random, 5)

        if self.torch_delta_getter is not None:
            torch_delta_random = self.torch_to_numpy(self.torch_delta_getter(op_torch))
            numpy_delta_random = op_numpy.delta(input_random, chain_output_random).sum(0)
            np.testing.assert_array_almost_equal(numpy_delta_random, torch_delta_random, 5)
