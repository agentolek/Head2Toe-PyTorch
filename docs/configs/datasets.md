# Dataset configuration files

Each data set has it own configuration file for hyperparameter manipulation. 
Function get_dataset_config was also included to import correct ConfigDict from
a file and to specific backbone model. 

## get_dataset_config
::: head2toe.configs.config_utils.get_dataset_config

## Dataset ConfigDict structure
### General parameters
- dataset - name of the dataset
- output_head_type - valid values are nohidden, frozen_XXX, trainable_XXX, where XXX is the size of the hidden layer
- output_head_zeroinit - boolean
- output_size - target number of classes in given dataset

### Learning parameters
- optimizer
- train_batch_size 
- eval_batch_size
- log_freq - number of epochs between which results will be logged. Can also be set to None in which case it defaults to 10% of training steps.
- group_lrp_regularizer_coef
- group_lrp_regularizer_r
- group_lrp_regularizer_p
- use_cosine_decay

### Backbone model parameters
- learning_rate 
- l1_regularizer 
- l2_regularizer
- keep_fraction
- training_steps 
- target_size 
- input_size

## Example ConfigDict
    CONFIG = ConfigDict(
    {
        "dataset": "caltech101",
        "output_head_type": "nohidden",
        "output_head_zeroinit": False,
        "output_size": 102,
        "learning_params": ConfigDict(
            {
                "optimizer": "adam",
                "train_batch_size": 32,
                "eval_batch_size": 50,
                "log_freq": None,
                "group_lrp_regularizer_coef": 1e-4,
                "group_lrp_regularizer_r": 2.0,
                "group_lrp_regularizer_p": 1.0,
                "use_cosine_decay": True,
                "model_params": ConfigDict(
                {
                    "learning_rate": 0.01,
                    "l1_regularizer": 0.00001,
                    "l2_regularizer": 0.00001,
                    "keep_fraction": 0.01,
                    "training_steps": 5000,
                    "target_size": 8192,
                    "input_size": 240,
                }
            }
        ),
    })