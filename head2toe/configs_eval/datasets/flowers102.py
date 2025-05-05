from ml_collections import ConfigDict

FLOWERS102CONFIG = ConfigDict(
    {
        "dataset": "Flowers",
        "input_size": 240,
        "output_size": 102,
        "learning_params": ConfigDict(
            {
                "train_batch_size": 32,
                "eval_batch_size": 50,
                "resnet50": ConfigDict(
                    {
                        # TODO: some of these are backbone-independent and should be moved over
                        "optimizer": "adam",  # adadelta, adadelta_adaptive, sgd
                        "learning_rate": 0.1,
                        "grad_clip_value": -1.0,  # Applied if positive.
                        "l1_regularizer": 0.00001,
                        "l2_regularizer": 0.00001,
                        # "group_lrp_regularizer_coef": 0.0,
                        # "group_lrp_regularizer_r": 2.0,
                        # "group_lrp_regularizer_p": 1.0,
                        # "group_lrp_is_embedding": False,
                        "training_steps": 500,
                        # "data_fraction": 1.0,
                        # "cached_eval": True,
                        "use_cosine_decay": True,
                        # "finetune_lr_multiplier": 1.0,
                        # "finetune_steps_multiplier": 1.0,
                        # ('', 'unit_vector', 'per_feature')
                        # "feature_normalization": "unit_vector",
                        # nohidden, random_100, random_1000, trainable_100, trainable_1000
                        # "output_head_type": "nohidden",
                        # "output_head_zeroinit": False,
                        "log_freq": 50,
                    }
                ),
            }
        ),
    }
)
