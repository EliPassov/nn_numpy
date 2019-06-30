from NN import *


def conv_net1():
    layers = []
    add_conv_layer(layers, 3, 8, 5, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 8, 16, 5, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 16, 16, 5, 1)
    layers.append(FlattenLayer())
    add_fc_layer(layers, 1024, 64, Relu)
    add_fc_layer(layers, 64, 10, Softmax)
    return Network(layers)


def conv_net2():
    layers = []
    add_conv_layer(layers, 3, 16, 5, 2)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 16, 32, 3, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 32, 64, 3, 1)
    layers.append(FlattenLayer())
    add_fc_layer(layers, 1024, 64, Relu)
    add_fc_layer(layers, 64, 10, Softmax)
    return Network(layers)
