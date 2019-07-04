import unittest
from time import time

import numpy as np
import torch

from conv_cython import conv_forward, conv_backward, conv_delta


class TestConv(unittest.TestCase):
    def check_conv(self, batch, h, w, in_filter, out_filter, kernel, stride, padding):
        input_shape = (batch, h, w, in_filter)
        output_shape = (batch, (h - kernel + 2 * padding) // stride + 1, (w - kernel + 2 * padding) // stride + 1, out_filter)

        # differences are pretty large so lower precision is required
        # in_filter=1 ==> 4, in_filter<10 ==> 3, in_filter >=10 ==> 2
        # normalizing input value might help but it's an over-kill
        check_precision = 4-np.ceil(np.log10(in_filter))

        conv_torch = torch.nn.Conv2d(in_filter, out_filter, kernel, stride, padding, bias=False)
        conv_torch.zero_grad()

        weights = conv_torch.weight.data.permute(0, 2, 3, 1).numpy()

        input_ones = torch.ones(input_shape, requires_grad=True)
        torch_input_ones = input_ones.permute(0, 3, 1, 2)
        input_ones = input_ones.detach().numpy()

        chain_output_ones = torch.ones(output_shape)
        torch_chain_output_ones = chain_output_ones.permute(0, 3, 1, 2)
        chain_output_ones = chain_output_ones.numpy()

        torch_result_ones = conv_torch(torch_input_ones)
        torch_input_ones.retain_grad()
        torch_result_ones.backward(torch_chain_output_ones)
        torch_result_ones = torch_result_ones.permute(0, 2, 3, 1).detach().numpy()
        torch_backward_ones = torch_input_ones.grad.permute(0, 2, 3, 1).detach().numpy()
        torch_delta_ones = conv_torch.weight.grad.permute(0, 2, 3, 1).detach().numpy()

        cython_result_ones = conv_forward(input_ones, weights, stride, padding)
        cython_backward_ones = conv_backward(input_ones, weights, chain_output_ones, stride, padding)
        cython_delta_ones = np.array(conv_delta(input_ones, weights, chain_output_ones, stride, padding)).sum(0)

        np.testing.assert_array_almost_equal(cython_result_ones, torch_result_ones, check_precision)
        np.testing.assert_array_almost_equal(cython_backward_ones, torch_backward_ones, check_precision)
        np.testing.assert_array_almost_equal(cython_delta_ones, torch_delta_ones, check_precision)

        conv_torch.zero_grad()

        input_random = torch.randn(input_shape, requires_grad=True)
        torch_input_random = input_random.permute(0, 3, 1, 2)
        input_random = input_random.detach().numpy()

        chain_output_random = torch.randn(output_shape)
        torch_chain_output_random = chain_output_random.permute(0, 3, 1, 2)
        chain_output_random = chain_output_random.numpy()

        torch_result_random = conv_torch(torch_input_random)
        torch_input_random.retain_grad()
        torch_result_random.backward(torch_chain_output_random)
        torch_result_random = torch_result_random.permute(0, 2, 3, 1).detach().numpy()
        torch_backward_random = torch_input_random.grad.permute(0, 2, 3, 1).detach().numpy()
        torch_delta_random = conv_torch.weight.grad.permute(0, 2, 3, 1).detach().numpy()

        cython_result_random = conv_forward(input_random, weights, stride, padding)
        cython_backward_random = conv_backward(input_random, weights, chain_output_random, stride, padding)
        cython_delta_random = np.array(conv_delta(input_random, weights, chain_output_random, stride, padding)).sum(0)

        np.testing.assert_array_almost_equal(torch_result_random, cython_result_random, check_precision)
        np.testing.assert_array_almost_equal(cython_backward_random, torch_backward_random, check_precision)
        np.testing.assert_array_almost_equal(cython_delta_random, torch_delta_random, check_precision)


    def test_basic(self):
        self.check_conv(batch=1, h=21, w=21, in_filter=1, out_filter=1, kernel=3, stride=1, padding=0)

    def test_batch(self):
        self.check_conv(batch=4, h=21, w=21, in_filter=1, out_filter=1, kernel=3, stride=1, padding=0)

    def test_hw(self):
        self.check_conv(batch=1, h=10, w=20, in_filter=1, out_filter=1, kernel=3, stride=1, padding=0)

    def test_k1(self):
        self.check_conv(batch=1, h=10, w=20, in_filter=1, out_filter=1, kernel=1, stride=1, padding=0)

    def test_k5(self):
        self.check_conv(batch=1, h=10, w=20, in_filter=1, out_filter=1, kernel=5, stride=1, padding=0)

    def test_out_filters(self):
        self.check_conv(batch=1, h=5, w=5, in_filter=1, out_filter=4, kernel=3, stride=1, padding=0)

    def test_in_filter(self):
        self.check_conv(batch=1, h=21, w=35, in_filter=4, out_filter=1, kernel=3, stride=1, padding=0)

    def test_in_out_filter(self):
        self.check_conv(batch=1, h=21, w=35, in_filter=4, out_filter=6, kernel=3, stride=1, padding=0)

    def test_padding(self):
        self.check_conv(batch=1, h=3, w=3, in_filter=1, out_filter=1, kernel=3, stride=1, padding=1)

    def test_padding_k5(self):
        self.check_conv(batch=1, h=21, w=35, in_filter=1, out_filter=1, kernel=5, stride=1, padding=2)

    def test_padding_k5_1(self):
        self.check_conv(batch=1, h=21, w=35, in_filter=1, out_filter=1, kernel=5, stride=1, padding=1)

    def test_stride(self):
        self.check_conv(batch=1, h=21, w=32, in_filter=1, out_filter=1, kernel=3, stride=2, padding=0)

    def test_stride_padding(self):
        self.check_conv(batch=1, h=21, w=35, in_filter=1, out_filter=1, kernel=3, stride=2, padding=1)

    def test_all(self):
        self.check_conv(batch=32, h=32, w=32, in_filter=32, out_filter=16, kernel=3, stride=1, padding=1)
