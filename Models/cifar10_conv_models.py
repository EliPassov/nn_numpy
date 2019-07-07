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


def conv_net2_gap():
    layers = []
    add_conv_layer(layers, 3, 16, 5, 2)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 16, 32, 3, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 32, 64, 3, 1)
    layers.append(GlobalAveragePool())
    layers.append(FlattenLayer())
    add_fc_layer(layers, 64, 10, Softmax)
    return Network(layers)


def conv_net3():
    layers = []
    add_conv_layer(layers, 3, 16, 7, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 16, 32, 3, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 32, 32, 3, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 32, 32, 3, 1)
    layers.append(FlattenLayer())
    add_fc_layer(layers, 512, 128, Relu)
    add_fc_layer(layers, 128, 10, Softmax)
    return Network(layers)


def conv_net4():
    layers = []
    add_conv_layer(layers, 3, 16, 3, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 16, 16, 3, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 16, 32, 3, 1)
    add_conv_layer(layers, 32, 16, 1, 1)
    add_conv_layer(layers, 16, 32, 3, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 32, 64, 3, 1)
    add_conv_layer(layers, 64, 32, 1, 1)
    add_conv_layer(layers, 32, 64, 3, 1)
    layers.append(FlattenLayer())
    add_fc_layer(layers, 1024, 256, Relu)
    add_fc_layer(layers, 256, 10, Softmax)
    return Network(layers)


def conv_net4_gap():
    layers = []
    add_conv_layer(layers, 3, 16, 3, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 16, 16, 3, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 16, 32, 3, 1)
    add_conv_layer(layers, 32, 16, 1, 1)
    add_conv_layer(layers, 16, 32, 3, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 32, 64, 3, 1)
    add_conv_layer(layers, 64, 32, 1, 1)
    add_conv_layer(layers, 32, 64, 3, 1)
    layers.append(GlobalAveragePool())
    layers.append(FlattenLayer())
    add_fc_layer(layers, 64, 10, Softmax)
    return Network(layers)


def conv_net5():
    layers = []
    add_conv_layer(layers, 3, 16, 5, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 16, 24, 3, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 24, 48, 3, 1)
    add_conv_layer(layers, 48, 24, 1, 1)
    add_conv_layer(layers, 24, 48, 3, 1)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 48, 64, 3, 1)
    add_conv_layer(layers, 64, 32, 1, 1)
    add_conv_layer(layers, 32, 64, 3, 1)
    add_conv_layer(layers, 64, 32, 1, 1)
    add_conv_layer(layers, 32, 64, 3, 1)
    layers.append(FlattenLayer())
    add_fc_layer(layers, 1024, 256, Relu)
    add_fc_layer(layers, 256, 10, Softmax)
    return Network(layers)


def lenet():
    layers = []
    add_conv_layer(layers, 3, 6, 5, 1, 0)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 6, 16, 5, 1, 0)
    layers.append(Maxpool(2, 2))
    layers.append(FlattenLayer())
    add_fc_layer(layers, 400, 120, Relu)
    add_fc_layer(layers, 120, 84, Relu)
    add_fc_layer(layers, 84, 10, Softmax)
    return Network(layers)


def lenet_dropout():
    layers = []
    add_conv_layer(layers, 3, 6, 5, 1, 0)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 6, 16, 5, 1, 0)
    layers.append(Maxpool(2, 2))
    layers.append(FlattenLayer())
    add_fc_layer(layers, 400, 120, Relu, 0.05)
    add_fc_layer(layers, 120, 84, Relu)
    add_fc_layer(layers, 84, 10, Softmax)
    return Network(layers)


def fat_lenet():
    layers = []
    add_conv_layer(layers, 3, 12, 5, 1, 0)
    layers.append(Maxpool(2, 2))
    add_conv_layer(layers, 12, 24, 5, 1, 0)
    layers.append(Maxpool(2, 2))
    layers.append(FlattenLayer())
    add_fc_layer(layers, 600, 150, Relu)
    add_fc_layer(layers, 150, 90, Relu)
    add_fc_layer(layers, 90, 10, Softmax)
    return Network(layers)