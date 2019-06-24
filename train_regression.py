from NN import *


def train_regression():
    from sklearn import datasets

    X, y = datasets.make_moons(400, noise=0.20)
    # plt.scatter(X[:, 0], X[:, 1], s=40, c=y, cmap=plt.cm.Spectral)

    train_x, test_x = X[:320], X[320:]
    train_y, test_y = y[:320], y[320:]

    hidden_l = 500

    layers = [
        FullyConnected((2,hidden_l)),
        Bias(hidden_l),
        Relu(),
        FullyConnected((hidden_l, 2)),
        Bias(2),
        Softmax()
    ]

    loss = CrossEntropy()
    net=Network(layers,loss,regularizations=None)

    lr=0.1
    epochs=10000
    batch_size=32
    # lr=lr/batch_size

    for epoch in range(epochs):
        total_loss=0
        total_corrects = 0
        for b in range(len(train_x)//batch_size):
            # x = np.linspace(0,1,batch_size)
            # y = np.linspace(0,1,batch_size)
            #
            # a1,a2,b = 3,-2,2
            #
            # target = a1 * x + a2 * y + b
            # data = np.vstack((x,y)).transpose()

            # data = target + np.random.randn(10)*0.1

            data, target = train_x[b*batch_size:(b+1)*batch_size], train_y[b*batch_size:(b+1)*batch_size]

            label_one_hot = np.zeros((batch_size, 2))
            label_one_hot[np.arange(batch_size), target] = 1

            batch_loss, mid_res = net.train_prop(data, label_one_hot, lr)
            total_corrects += (mid_res[-1].argmax(1) == label_one_hot.argmax(1)).sum()

            total_loss += batch_loss.sum()

        print ('epoch:', epoch, 'Loss: %.2f ' % total_loss, 'Corrects: %.2f' % (100*total_corrects/len(train_x)), 'Weights: %.2f' % np.abs(layers[4].w).mean())


if __name__ == '__main__':
    train_regression()