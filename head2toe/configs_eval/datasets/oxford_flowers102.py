from ml_collections import ConfigDict


CONFIG = ConfigDict(
    {
        "dataset": "oxford_flowers102",
        "output_head_type": "nohidden",  # valid values: nohidden, frozen_XXX, trainable_XXX, where XXX is the size of the hidden layer
        "output_head_zeroinit": False,
        "output_size": 102,
        "learning_params": ConfigDict(
            {
                "optimizer": "adam",
                "train_batch_size": 32,
                "eval_batch_size": 50,
                "log_freq": "auto",
                "group_lrp_regularizer_coef": 1e-4,
                "group_lrp_regularizer_r": 2.0,
                "group_lrp_regularizer_p": 1.0,
                "use_cosine_decay": True,
                "model_params": None,
            }
        ),
    }
)

resnet50 = ConfigDict(
    {
        "learning_rate": 0.01,
        "l1_regularizer": 0.00001,
        "l2_regularizer": 0.00001,
        "keep_fraction": 0.1,
        "training_steps": 5000,
        "target_size": 512,
        "input_size": 240,
    }
)

vitB16 = ConfigDict(
    {
        "learning_rate": 0.01,
        "l1_regularizer": 0.00001,
        "l2_regularizer": 0.00001,
        "keep_fraction": 0.02,
        "training_steps": 500,
        "target_size": 768,
        "input_size": 224,
    }
)
