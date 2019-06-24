from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import numpy as np

from NN import *


def linear_regression():
    size=12
    a,b = np.random.randint(10, size=2)
    print ('coeffs: ',a, b)
    noise =  np.random.normal(0,0.5,(size))
    x = np.random.rand(size)*10
    y = x * a + b + noise

    print ('noise: ', 0.5*(noise**2).sum())
    # plt.figure()
    # plt.scatter(x,y)
    # plt.show()


    layers =[
        FullyConnected((1, 1)),
        Bias(size=(1)),
        # Relu()
    ]
    loss = L2Error()

    net=Network(layers,loss)

    alpha=0.02
    epoch=100
    batch_size=4

    for i in range(epoch):
        total_loss=0
        for j in range(size/batch_size):
            x_batch = np.expand_dims(x[j*batch_size:(j+1)*batch_size], 1)
            y_batch = np.expand_dims(y[j*batch_size:(j+1)*batch_size], 1)
            batch_loss = net.train_prop(x_batch,y_batch,alpha)
            total_loss+= np.asscalar(batch_loss.sum())
            # print('epoch: {}, batch: {}, loss: {} '.format(i, j, batch_loss))
        print ('epoch:', epoch, 'Total loss:', total_loss, 'weights', ','.join([str(layer.w) for layer in layers if isinstance(layer, WeightsLayer)]))


def digits():
    from sklearn import datasets

    digits = datasets.load_digits()
    one_hot_target = np.zeros((digits.target.shape[0],10))
    for i in range(len(one_hot_target)):
        one_hot_target[i,digits.target[i]]=1

    x,x_test,y,y_test=train_test_split(digits.data, one_hot_target, random_state=42)

    layers =[
        FullyConnected((64,32)),
        Bias(size=(32)),
        LRelu(),
        FullyConnected((32,32)),
        Bias(size=(32)),
        LRelu(),
        FullyConnected((32, 10)),
        Bias(size=(10)),
        Softmax()
    ]
    loss = L2Error()
    # loss = CrossEntropy()
    regularizations=[L2WeightRegularization(lambda_reg=0.00001)]

    net=Network(layers,loss,regularizations)

    alpha=0.005
    epochs=10000
    batch_size=30

    for epoch in range(epochs):
        total_loss=0
        for j in range(len(x)//batch_size):
            x_batch = x[j*batch_size:(j+1)*batch_size]
            y_batch = y[j*batch_size:(j+1)*batch_size]
            batch_loss, mid_res = net.train_prop(x_batch,y_batch,alpha)
            total_loss+= np.asscalar(batch_loss.sum())
            # print('epoch: {}, batch: {}, loss: {} '.format(i, j, batch_loss))
        res, _ = net.forward_prop(x_test, False)
        accuracy = (np.argmax(y_test, axis=1)==np.argmax(res, axis=1)).sum()/float(len(y_test))
        abs_max_weight = max([np.abs(l.w).max() for l in net.layers if isinstance(l, MultiplicativeWeightsLayer)])
        abs_min_weight = min([np.abs(l.w).min() for l in net.layers if isinstance(l, MultiplicativeWeightsLayer)])
        max_weight = min([l.w.max() for l in net.layers if isinstance(l, MultiplicativeWeightsLayer)])
        min_weight = min([l.w.min() for l in net.layers if isinstance(l, MultiplicativeWeightsLayer)])
        max_bias = max([np.abs(l.w).max() for l in net.layers if isinstance(l, AddativeWeightsLayer)])
        max_neuron = max([n.max() for n in mid_res])
        min_neuron = min([n.min() for n in mid_res])
        weights_square = sum([(layer.w**2).sum() for layer in layers if isinstance(layer, MultiplicativeWeightsLayer)])
        if accuracy>0.55:
            alpha=0.001
        if epoch%10==0:
            print ('epoch:', epoch, 'Loss: %.2f ' % total_loss, 'Accuracy: %.2f' % (accuracy*100), 'min,max (abs): %.2f(%.2f),%.2f(%.2f)' % (min_weight ,abs_min_weight , max_weight, abs_max_weight), 'W square sum: %.2f' % weights_square, 'Min, Max neuron %.2f, %.2f' % (min_neuron,max_neuron))


if __name__=='__main__':
    # linear_regression()
    digits()