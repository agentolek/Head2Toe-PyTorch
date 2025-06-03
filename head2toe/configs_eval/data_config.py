from ml_collections import ConfigDict


DEFAULTCONFIG = ConfigDict(
    {
        "dataset": None,
        "output_head_type": "nohidden",  # valid values: nohidden, frozen_XXX, trainable_XXX, where XXX is the size of the hidden layer
        "output_head_zeroinit": False,
        "output_size": None,
        "learning_params": ConfigDict(
            {
                "optimizer": "adam",
                "train_batch_size": 32,
                "eval_batch_size": 50,
                "log_freq": 50,
                "group_lrp_regularizer_coef": 1e-4,
                "group_lrp_regularizer_r": 2.0,
                "group_lrp_regularizer_p": 1.0,
                "use_cosine_decay": True,
                "model_params": None,
            }
        ),
    }
)
