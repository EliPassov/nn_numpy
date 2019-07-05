from time import time

import numpy as np
import pandas as pd


class CifarLoader:
    def __init__(self, data_path, has_labels, batch_size, allow_partial_batch=False, normalize=True, use_pandas=True, transform = lambda x : x):
        """
        Provides a data loader which provides a single batch when get_batch is called, after each epoch, the loader
        needs to be reset to shuffle the data using the reset function. (Reset is tricky to implement in a generator,
        hence this class is not one).
        :param data_path: Path to data file with 3073 columns of Cifar data in text, first column is labels
        :param has_labels: True if labels are given, False otherwise (skip the first column)
        :param batch_size: Batch size to load the data
        :param allow_partial_batch: Allow returning partial batch for the last batch of the epoch if True, if false
        skips the last batch if partial (Default False)
        :param normalize: Apply normalization of subtracting mean and dividing by standard deviation. The values are
        hardcoded and were calculated from entire train data, same values will be used for validation/test. (Default True)
        :param use_pandas: Allow using pandas for loading data as it is much faster (Default True)
        """
        self.has_labels = has_labels
        self.shuffle = has_labels and False
        self.batch_size = batch_size
        self.allow_partial_batch = allow_partial_batch
        self.transform = transform

        t_start=time()
        if use_pandas:
            data = pd.read_csv(data_path, header=None, nrows=50000)
            self.data = data.iloc[:, 1:].as_matrix().astype(np.float32)
            if has_labels:
                self.labels = data.iloc[:, 0].as_matrix().astype(np.int32)-1
            del data
        # slower numpy loader
        else:
            with open(data_path, 'r') as f:
                if has_labels:
                    data = np.genfromtxt(f, dtype=np.float32, delimiter=',', max_rows=50000)
                    self.data = data[:, 1:]
                    self.labels = data[:, 0].astype(int)-1
                    del data
                else:
                    self.data = np.genfromtxt(f, dtype=np.float32, delimiter=',', usecols=range(1,3073), max_rows=50000)
        print('Done reading {} read {} rows, took {}'.format(data_path, self.data.shape[0], time()-t_start))
        assert self.data.shape[1] == 32*32*3
        # if normalize:
        #     self.data = (self.data - 0.47462174)/0.2513756 # values calculated from train

        self.data = np.transpose(self.data.reshape(-1,3,32,32), (0,2,3,1))
        if normalize:
            # Hardcoded after running calculation on train data only
            train_means = np.array([0.4924936, 0.4833529, 0.44801897], dtype=np.float32)
            train_stds = np.array([0.24669416, 0.24318807, 0.26166376], dtype=np.float32)

            self.data = (self.data - train_means)/train_stds

        if normalize:
            self.data.mean()

        self.reset()

        self.data_size = self.data.shape[0]
        self.batches = self.data_size // batch_size + (allow_partial_batch * ((self.data_size % batch_size) > 0))

    def reset(self):
        if self.shuffle:
            shuffle_indices = np.arange(len(self.data))
            np.random.shuffle(shuffle_indices)
            self.data = self.data[shuffle_indices]
            self.labels = self.labels[shuffle_indices]
        self.running_index = 0

    def get_batch(self):
        if self.allow_partial_batch:
            new_index = min(self.running_index + self.batch_size, self.data_size)
        else:
            new_index = self.running_index + self.batch_size
        data = self.data[self.running_index : new_index]

        # Augmentations
        for b in range(data.shape[0]):
            data[b, ...] = self.transform(data[b, ...])

        if self.has_labels:
            result = (data, self.labels[self.running_index: new_index])  #.reshape(self.batch_size, 32, 32, 3), \
        else:
            result =  data # .reshape(self.batch_size, 32, 32, 3)
        self.running_index = new_index
        return result


