import argparse
import json
from enum import Enum

from DataSets.cifar10_text import CifarLoader
from DataSets.augmentations import STANDARD_AUGMENTATIONS
from Models.cifar10_fc_models import *
from Models.cifar10_conv_models import *
from test_validation import run_test, run_validation
from train import run_train

from NN import *


class RunMode(Enum):
    TRAIN = 1,
    VALIDATION = 2,
    TEST = 3


def setup():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backup_folder", action="store", default=None)
    parser.add_argument("--batch_size", action="store", default=None)
    parser.add_argument("--net_name", action="store", default=None)
    parser.add_argument("--training_config_path", action="store", default=None)
    parser.add_argument("--trained_net_path", action="store", default=None)
    parser.add_argument("--train_data_path", action="store", default=None)
    parser.add_argument("--val_data_path", action="store", default=None)
    parser.add_argument("-v", action='store_true', default=False, dest='run_validation')
    parser.add_argument("-dn", action='store_true', default=False, dest='dont_normalize')
    parser.add_argument("--test_results_file", action='store', default=None)
    return parser.parse_args()


def parse_args(args):
    if args.run_validation:
        run_mode = RunMode.VALIDATION
    elif args.test_results_file is not None:
        run_mode = RunMode.TEST
    else:
        run_mode = RunMode.TRAIN

    net_name = args.net_name
    test_results_file = args.test_results_file

    if run_mode==RunMode.TRAIN:
        assert args.backup_folder is not None
        backup_folder = args.backup_folder
        if args.training_config_path is None:
            print('No training config path was provided, using default setting from .json in main folder')
            args.training_config_path = 'training_config.json'
        with open(args.training_config_path, 'r') as f:
            training_config_args = json.load(f)
        if args.batch_size is not None:
            batch_size = int(args.batch_size)
            if 'batch_size' in training_config_args and training_config_args['batch_size'] != batch_size:
                print('Different batch size in run script and training config, using the former of the two {}'
                      .format(batch_size))
            training_config_args['batch_size'] = batch_size
        elif 'batch_size' not in training_config_args:
            raise ValueError('missing batch size from both run script and training config')
        else:
            batch_size = training_config_args['batch_size']

        normalize = training_config_args['normalize']
        train_loader = CifarLoader(args.train_data_path, True, batch_size, allow_partial_batch=False,
                                   normalize=normalize, transform=STANDARD_AUGMENTATIONS)
    else:
        batch_size = int(args.batch_size) if args.batch_size is not None else 32
        backup_folder = None
        normalize = not args.dont_normalize
        train_loader = None
        training_config_args = None

    has_labels = not (run_mode == RunMode.TEST)
    val_loader = CifarLoader(args.val_data_path, has_labels, batch_size, allow_partial_batch=True, normalize=normalize)

    if args.trained_net_path is not None:
        assert run_mode != RunMode.TRAIN, "loading saved net is not supported in train mode"
        net = load_forward_net(args.trained_net_path)
    elif args.net_name is not None:
        assert args.net_name in globals(), "No net named " + net_name
        net = globals()[args.net_name]()
    else:
        raise ValueError('Either --trained_net_path or --net_name must be provided')

    return net, batch_size, backup_folder, train_loader, val_loader, test_results_file, run_mode, net_name, training_config_args


if __name__ == '__main__':
    args = setup()
    net, batch_size, backup_folder, train_loader, val_loader, test_results_file, run_mode, net_name, training_config_args = parse_args(args)

    if run_mode == RunMode.VALIDATION:
        res = run_validation(net, val_loader)
        print('Validation result: {:.2f}'.format(res*100))
    elif run_mode == RunMode.TEST:
        print('Running classification')
        run_test(net, val_loader, test_results_file)
        print('Done running classification, saved result to {}'.format(test_results_file))
    else:
        print('Training {}, writing to {}'.format(net_name, backup_folder))
        run_train(net, backup_folder, train_loader, val_loader, net_name, training_config_args)


    # train_path = '/home/eli/Eli/bio_algo_hw/hw1/data/train.csv'
    # val_path = '/home/eli/Eli/bio_algo_hw/hw1/data/validate.csv'
    # write_folder = "/home/eli/Eli/bio_algo_hw/hw1/results/n_512_256_128_64_lr_01_e60_lrd_20_01_WL2_0001_normalized"
    # net_name = "changing_drop_4_layers"
    #
    # layers = create_net()
    # # net_path = ""
    # # layers = load_net(net_path)
    #
    # loss = CrossEntropy()
    # # loss = L2Error()
    # regularizations=[L2WeightRegularization(lambda_reg=0.001)]
    # # regularizations = None
    #
    # net=Network(layers,loss,regularizations)
    #
    # print('Training {}'.format(write_folder))
    #
    # train(train_path, val_path, write_folder, net, net_name)
