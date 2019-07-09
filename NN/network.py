from time import time
import pickle

import numpy as np

from .base import *
from .regularizations import *
from .layers import *
from .activations import *
from .losses import SoftmaxCrossEntropy


class Network:
    def __init__(self, layers, loss_layer=SoftmaxCrossEntropy()):
        assert loss_layer is None or isinstance(loss_layer, LossLayer)
        for layer in layers:
            assert isinstance(layer, Layer)
        self.layers = layers
        self.loss_layer = loss_layer
        self.optimizer_set = False

    def set_optimizer_and_regularizations(self, optimizer_class, regularizations=None):
        self.regularizations = regularizations
        for layer in self.layers:
            if isinstance(layer, WeightsLayer):
                layer.set_optimizer(optimizer_class)
                if isinstance(layer, MultiplicativeWeightsLayer):
                    layer.set_regularizations(regularizations)

    @classmethod
    def get_forward_network(cls, layers):
        print('Loading network for forward pass only')
        return cls(layers, None)

    def forward_prop(self, X, is_train=True, time_layers=False):
        last = X
        mid_res = [X]
        if time_layers:
            t_start = time()
        for i, layer in enumerate(self.layers):
            if not is_train:
                if isinstance(layer, DropOut):
                    continue
            if time_layers:
                t = time()
            last = layer.forward(last)
            if time_layers:
                print('{} {} {:6.4f}'.format(i, type(layer).__name__, time()-t))
            mid_res.append(last)
        if time_layers:
            print("\n Total forward time: {}\n".format(time()-t_start))
        return mid_res[-1], mid_res

    def get_loss(self, X, ground_truth):
        res = self.loss_layer.forward(X, ground_truth)
        if self.regularizations is not None:
            for regularization in self.regularizations:
                if isinstance(regularization, WeightRegularization):
                    res += regularization.forward_loss(self.layers)
        return res

    def train_prop(self, X, ground_truth, rate, time_layers=False):
        res, mid_res = self.forward_prop(X, is_train=True, time_layers=time_layers)
        # mid_res = [m.mean(axis=0) for m in mid_res]
        loss = self.get_loss(res, ground_truth)
        last_chain = self.loss_layer.backward_chain(res, ground_truth)
        if time_layers:
            t_start = time()
        for i, layer in enumerate(reversed(self.layers)):
            previous_chain = last_chain
            if i < len(self.layers):  # don't calculate for the last one
                if time_layers:
                    t = time()
                last_chain = layer.backward_chain(mid_res[-i - 2], mid_res[-i - 1], last_chain)
                if time_layers:
                    print("{}, {} (backprop), {:6.4f}".format(i, type(layer).__name__,time()-t))
            if isinstance(layer, WeightsLayer):
                if time_layers:
                    t0 = time()
                if time_layers:
                    t1 = time()
                layer.calc_date_and_update(mid_res[-i - 2], previous_chain, rate)
                if time_layers:
                    print("{}, {} {} (delta & update), {:6.4f}, {:6.4f}".format(i, type(layer).__name__, layer.w.shape, t1 - t0, time() - t1))
        if time_layers:
            print("\n Total backprop time: {}\n---------------------------------".format(time() - t_start))

        return loss, mid_res

    def save(self, write_path):
        with open(write_path, 'wb') as f:
            pickle.dump(self.layers, f)


def load_forward_net(net_layers_path):
    with open(net_layers_path, 'rb') as f:
        layers = pickle.load(f)

    return Network.get_forward_network(layers)


def add_fc_layer(layers, prev_neurons,  neurons, non_linearity=None, dropout_rate=None):
    layers.append(FullyConnected((prev_neurons, neurons)))
    layers.append(Bias(neurons))
    if non_linearity is not None:
        layers.append(non_linearity())
    if dropout_rate is not None and dropout_rate > 0:
        layers.append(DropOut(dropout_rate))


def create_fc_layers(hidden_layers_config, input_size=3072, output_size=10, activation=Relu,
                  last_activation=Softmax, dropout_rates=None):
    """
    Create network layers (forward network
    :param hidden_layers_config: list of number of neurons in each hidden layer
    :param input_size: size of input layer (default 3072)
    :param output_size: size of output layer (number of classes) (default 10)
    :param activation: which non-linearity to use on non final layers (default Relu)
    :param last_activation: which non-linearity to use on final layer (default Softmax)
    :param dropout_rates: either None, float or list of dropout rates for each layer (default None)
    :return:
    """
    # hidden_layers_config = [512, 256, 128, 64]
    # dropout_rates = [0.1,0.1,0.1]

    if dropout_rates is None:
        dropout_rates = [None]*(len(hidden_layers_config))
    elif isinstance(dropout_rates, float):
        dropout_rates = [dropout_rates] * (len(hidden_layers_config)) + [None]
    else:
        assert isinstance(dropout_rates, list)
        dropout_rates = dropout_rates + [None]
    assert len(dropout_rates) == len(hidden_layers_config) + 1

    prev_neurons_list = [input_size] + hidden_layers_config
    neurons_list = hidden_layers_config + [output_size]

    layers = []

    for i in range(len(prev_neurons_list)):
        layer_activation = activation if i < len(prev_neurons_list) - 1 else last_activation
        add_fc_layer(layers, prev_neurons_list[i], neurons_list[i], layer_activation, dropout_rates[i])

    return layers


def add_conv_layer(layers, in_filters, out_filters, kernel, stride, padding=None, non_linearity=Relu):
    if padding is None:
        padding = kernel // 2
    layers.append(Convolutional(in_filters, out_filters, kernel, stride, padding))
    layers.append(Bias(out_filters))
    layers.append(non_linearity())
