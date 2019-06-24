from NN import *


def conv_net1():
    layers = []
    add_conv_layer(layers, 3, 8, 5, 1)
    layers.append(Maxpool(2,2))
    add_conv_layer(layers, 8, 16, 5, 1)
    layers.append(Maxpool(2,2))
    add_conv_layer(layers, 16, 16, 5, 1)
    layers.append(FlattenLayer())
    add_fc_layer(layers, 1024, 64, Relu)
    add_fc_layer(layers, 64, 10, Softmax)
    return Network(layers)
