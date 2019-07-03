import os
import datetime as dtm
from warnings import warn
from functools import partial

import numpy as np

from NN import *
from test_validation import run_validation

def run_train(net, write_folder, train_loader, val_loader, net_name, training_config_args):
    if not os.path.exists(write_folder):
        os.mkdir(write_folder)
    elif 'test' not in write_folder:
        warn('Trying to run on existing folder!!! {}'.format(write_folder))
    log_path = os.path.join(write_folder,"log.txt")
    with open(log_path, 'w') as f:
        f.write('time, epoch, train_loss, train_accuracy, test_accuracy, learning rate\n')

    lr = training_config_args['learning_rate']
    epochs = training_config_args['epochs']
    decay_epoch_step = training_config_args['decay_epoch_step']
    decay_rate = training_config_args['decay_rate']
    batch_size = training_config_args['batch_size']


    if training_config_args['optimizer'] == 'sgd':
        optimizer = VanilaSGD
    elif training_config_args['optimizer'] == 'momentum':
        optimizer = partial(MomentumSGD, momentum=training_config_args.get('optimizer_momentum',0.9))
    else:
        raise ValueError('No optimizer defined in training configuration')

    regularizations = []
    if hasattr(training_config_args, 'L2_regularization'):
        regularizations.append(L2WeightRegularization(training_config_args['L2_regularization']))
    if hasattr(training_config_args, 'L1_regularization'):
        regularizations.append(L1WeightRegularization(training_config_args['L1_regularization']))
    if len(regularizations) == 0:
        regularizations = None

    net.set_optimizer_and_regularizations(optimizer, regularizations)

    avg_accuracy, avg_loss = 0.0, 0.0

    # train_loader = CifarLoader(train_path, True, batch_size, normalize=True)
    # val_loader = CifarLoader(val_path, True, batch_size, True, normalize=True)

    for epoch in range(epochs):
        total_loss=0
        train_corrects = np.zeros(train_loader.data_size)
        if epoch>0 and epoch % decay_epoch_step==0:
            lr=lr*decay_rate
            # print('New lr %.5f' % lr)
        for b in range(train_loader.batches):
            data, label = train_loader.get_batch()
            label_one_hot = np.zeros((batch_size, 10), dtype=np.float32)
            label_one_hot[np.arange(batch_size), label] = 1
            batch_loss, mid_res = net.train_prop(data, label_one_hot, lr)

            total_loss += batch_loss.sum()
            train_corrects[b * batch_size:(b + 1) * batch_size] = mid_res[-1].argmax(-1) == label

            # print('epoch: {}, batch: {}, loss: {} '.format(epoch, b, batch_loss))
        train_accuracy = train_corrects.sum() / len(train_corrects)
        avg_accuracy = train_accuracy * 0.1 + avg_accuracy * 0.9
        avg_loss = total_loss * 0.1 + avg_loss * 0.9
        train_loader.reset()

        accuracy = run_validation(net, val_loader)

        if epoch%1==0:
            file_string = '{}, {}, {:.6f}, {:2.2f}, {:2.2f},{:.6f}\n'.format(
                format(dtm.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]), epoch,
                (total_loss/float(train_loader.data_size)), (train_accuracy*100), (accuracy*100), lr)

            with open(log_path, 'a+') as f:
                f.write(file_string)

            print (format(dtm.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]),' epoch:', epoch,
                   'Loss: %.6f ' % (total_loss/float(train_loader.data_size)),
                   'Train accuracy: %.2f' % (train_accuracy*100), 'Accuracy: %.2f' % (accuracy*100)
                   , 'Rate: %.6f ' % lr)

        write_path = os.path.join(write_folder, "{}_e_{}_ta_{}_va_{}.pckl".format(
            net_name, epoch, '{:.2f}'.format(train_accuracy*100).replace('.','_'),
            '{:.2f}'.format(accuracy*100).replace('.','_')))

        net.save(write_path)
