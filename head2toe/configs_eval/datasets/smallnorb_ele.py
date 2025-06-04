from ml_collections import ConfigDict


CONFIG = ConfigDict(
    {
        "dataset": "smallnorb_ele",
        "output_head_type": "nohidden",  # valid values: nohidden, frozen_XXX, trainable_XXX, where XXX is the size of the hidden layer
        "output_head_zeroinit": False,
        "output_size": 9,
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
        "target_size": 8192,
        "keep_fraction": 0.050,
        "learning_rate": 0.01,
        "training_steps": 5000,
        "l1_regularizer": 0.00100,
        "l2_regularizer": 0.00100,
        "input_size": 240,
    }
)


sNORB_Elev_vitB16 = ConfigDict(
    {
        "target_size": 15360,
        "keep_fraction": 0.020,
        "learning_rate": 0.01,
        "training_steps": 5000,
        "l1_regularizer": 0.00100,
        "l2_regularizer": 0.00100,
        "input_size": 224,
    }
)
