import unittest

import numpy as np
import torch

PERMUTE_3D_TO_TORCH = lambda x: x.permute(0, 3, 1, 2)
PERMUTE_3D_TO_NUMPY = lambda x: x.permute(0, 2, 3, 1)


class GenericNumpyVsPtorchTester(unittest.TestCase):
    def __init__(self, methodName, is_3d_input=True, torch_delta_getter=None, is_loss=False):
        """
        :param methodName: part of unittest.TestCase constructor
        :param is_3d_input: is 2d convolutional input or flattened input
        :param torch_delta_getter: the pytorch method for calculating weight derivative (None if the module does not have weights)
        :param is_loss: Is a loss module (Different input to forward and backward functions which include target data)
        """
        super(GenericNumpyVsPtorchTester, self).__init__(methodName)
        self.is_3d_input = is_3d_input
        self.torch_delta_getter = torch_delta_getter
        self.is_loss = is_loss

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
        :param input_shape: input shape of module
        :param kwargs: arguments for creating Pytorch and Numpy operations
        :return: Pytorch module, Numpy module, out shape
        """
        return NotImplementedError('Base function !!!')

    def get_random_input(self, shape, requires_grad=False):
        input_random = torch.randn(shape, requires_grad=requires_grad)
        torch_input_random = self.to_torch_shape(input_random)
        input_random = input_random.detach().numpy()
        return input_random, torch_input_random

    def get_random_gt(self, shape):
        """ To be used for specific loss overrides such as class number """
        return self.get_random_input(self, shape)

    def check_numpy_vs_pytorch(self, input_shape, **kwargs):
        op_torch, op_numpy, output_shape = self.get_ops_and_output_shape(input_shape, **kwargs)

        input_random, torch_input_random = self.get_random_input(input_shape, True)
        chain_output_random, torch_chain_output_random = self.get_random_input(output_shape)
        if self.is_loss:
            fake_gt_random, torch_fake_gt_random = self.get_random_gt(output_shape)
            op_args = [input_random, fake_gt_random]
            torch_op_args = [torch_input_random, torch_fake_gt_random]
        else:
            op_args = [input_random]
            torch_op_args = [torch_input_random]

        torch_result_random = op_torch(*torch_op_args)
        torch_input_random.retain_grad()
        if self.is_loss:
            torch_result_random.backward()
            torch_result_random = torch_result_random.item()
        else:
            torch_result_random.backward(torch_chain_output_random)
            torch_result_random = self.torch_to_numpy(torch_result_random)
        torch_backward_random = self.torch_to_numpy(torch_input_random.grad)

        numpy_result_random = op_numpy.forward(*op_args)

        backwards_args = [input_random, numpy_result_random, chain_output_random]
        if self.is_loss:
            numpy_result_random = numpy_result_random.sum(0)
            backwards_args = [input_random, fake_gt_random]

        numpy_backward_random = op_numpy.backward_chain(*backwards_args)

        np.testing.assert_array_almost_equal(numpy_result_random, torch_result_random, 5)
        np.testing.assert_array_almost_equal(numpy_backward_random, torch_backward_random, 5)

        if self.torch_delta_getter is not None:
            torch_delta_random = self.torch_to_numpy(self.torch_delta_getter(op_torch))
            numpy_delta_random = op_numpy.delta(input_random, chain_output_random).sum(0)
            np.testing.assert_array_almost_equal(numpy_delta_random, torch_delta_random, 5)
