# NN_Numpy
Neural network implementation in numpy. Designed to run on a textualized version of the Cifar10 data

## Prerequisites
* standard python 3 libraries
* numpy
* pandas (optional for quicker data loading)
* Cython
* The custom textualized Cifar dataset files

## Install

To build cython file, in main folder run:
```bash
python3 setup.py build_ext --inplace
```

# Running

## Classification
To run the network on the test set to get a classification results file, please provide a file path for the results 
(which signals the code to run classification), as well as a path to a pickle file which is a trained network's 
checkpoint and a path to the test set.
```bash
python3 main.py --trained_net_path <path_to_pickle_file> --test_results_file <path_to test.csv>
```

##### Optional arguments 
* -dn (dont_normalize): Should be added to classification/validation if the network was trained without normalization
* batch_size: the batch size for the loader, default is 32 for classification/validation. for training it will override 
the setting in the json file (see below)

## Validation
To run the network on the validation set with labels and get the accuracy score, use the -v setting and please provide a 
path to a pickle file which is a trained network's checkpoint as well as a path to the validation set path.
```bash
python3 main.py -v --trained_net_path <path_to_pickle_file> --val_data_path <path_to validate.csv>
```

##### Optional arguments ( same as above)

## Train
Run training of a network by loading the network, specifying the train and validation file paths and where to store 
checkpoints and the run's log. 

* **The Network** - 
All network configurations are documented separately and can be found by name in Models/cifar10_conv_models (Note the cifar10_fc_models file is not up to date, as regularizations have been moved to the .json config)  
To create your own network, simply add a new function creating the network in the file and specify components using the 
Network class constructor, layers classes and create_layers helper functions.
* **Train configuraion** - A .json file containing the training configuration is also required. If not is provided, 
 the code will use the default file from the main folder: *training_config.json* which also contains all the argument 
 you can set.

```bash
python3 main.py --net_name net1 --training_config_path <path_to_json_config> --batch_size 32 --backup_folder <folder_path> --train_data_path <path_to_train.csv> --val_data_path <path_to_validate.csv>
```

##### Optional arguments ( only batch_size, see above)

Note: The backup folder must not exist as the training script detect if it does to avoid over-writing previous training runs. 


