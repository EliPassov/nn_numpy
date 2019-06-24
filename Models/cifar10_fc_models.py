from NN import *


## Net names correspond to configuration in google-sheet

def net2():
    return Network(create_fc_layers([64]))

def net3():
    return Network(create_fc_layers([256, 64]))

def net4():
    return Network(create_fc_layers([256, 128, 64]))

def net5():
    return Network(create_fc_layers([256, 64], dropout_rates=0.1))

def net6():
    return Network(create_fc_layers([256, 128, 64], dropout_rates=0.1))

def net7():
    return Network(create_fc_layers([256, 64], dropout_rates=[0.5, 0.3, 0.1]))

def net8():
    return Network(create_fc_layers([256, 64], dropout_rates=[0.5, 0.3, 0.1]), regularizations=[L2WeightRegularization(0.0005)])

def net9():
    return net7()

def net10():
    return Network(create_fc_layers([256, 64], dropout_rates=[0.5, 0.3, 0.1]), regularizations=[L2WeightRegularization(0.01)])

def net11():
    return Network(create_fc_layers([512, 256, 128, 64], dropout_rates=[0.5, 0.5, 0.3, 0.3, 0.1]))

def net12():
    return Network(create_fc_layers([256, 64]), regularizations=[L2WeightRegularization(0.001)])

def net13():
    return Network(create_fc_layers([256, 64], dropout_rates=[0.5, 0.3, 0.1]), regularizations=[L2WeightRegularization(0.001)])

def net14():
    return Network(create_fc_layers([256, 64], dropout_rates=0.1), regularizations=[L2WeightRegularization(0.001)])

def net15():
    return net14()

def net16():
    return Network(create_fc_layers([256, 64]), regularizations=[L2WeightRegularization(0.001)])

def net17():
    return Network(create_fc_layers([256, 64], activation=LRelu), regularizations=[L2WeightRegularization(0.001)])

def net18():
    return Network(create_fc_layers([512, 256, 128, 64], dropout_rates=0.1), regularizations=[L2WeightRegularization(0.001)])

def net19():
    return Network(create_fc_layers([256, 64]), regularizations=[L2WeightRegularization(0.001)])

def net20():
    return Network(create_fc_layers([256, 64], dropout_rates=0.1), regularizations=[L2WeightRegularization(0.001)])

def net21():
    return Network(create_fc_layers([512, 256, 128, 64], dropout_rates=0.2), regularizations=[L2WeightRegularization(0.003)])

def net22():
    return Network(create_fc_layers([256, 64], dropout_rates=0.2), regularizations=[L2WeightRegularization(0.003)])
