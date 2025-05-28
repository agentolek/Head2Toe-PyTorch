from ml_collections import ConfigDict

FLOWERS102CONFIG = ConfigDict(
    {
        "dataset": "Flowers",
        "input_size": 224,
        "output_size": 102,
        # valid values: nohidden, frozen_XXX, trainable_XXX, where XXX is the size of the hidden layer
        "output_head_type": "nohidden",
        # the way this works in the og code - if true, first layer in output head
        # is initialized with zeros (???)
        "output_head_zeroinit": False,
        "learning_params": ConfigDict(
            {
                "train_batch_size": 32,
                "eval_batch_size": 50,
                "resnet50": ConfigDict(
                    {
                        # TODO: some of these are backbone-independent and should be moved over
                        "optimizer": "adam",  # adadelta, adadelta_adaptive, sgd
                        "learning_rate": 0.01,
                        # "grad_clip_value": -1.0,  # Applied if positive.
                        "l1_regularizer": 0.00001,
                        "l2_regularizer": 0.00001,
                        "group_lrp_regularizer_coef": 1e-4,
                        "group_lrp_regularizer_r": 2.0,
                        "group_lrp_regularizer_p": 1.0,
                        "group_lrp_is_embedding": False,
                        "keep_fraction": 0.1,
                        "training_steps": 500,
                        # "data_fraction": 1.0,
                        # "cached_eval": True,
                        "use_cosine_decay": True,
                        # "finetune_lr_multiplier": 1.0,
                        # "finetune_steps_multiplier": 1.0,
                        # ('', 'unit_vector', 'per_feature')
                        # "feature_normalization": "unit_vector", -> might not be necessary?
                        "log_freq": 50,
                        "target_size": 512,
                    }
                ),
                "vitB16": ConfigDict(
                    {
                        # TODO: some of these are backbone-independent and should be moved over
                        "optimizer": "adam",  # adadelta, adadelta_adaptive, sgd
                        "learning_rate": 0.01,
                        # "grad_clip_value": -1.0,  # Applied if positive.
                        "l1_regularizer": 0.00001,
                        "l2_regularizer": 0.00001,
                        "group_lrp_regularizer_coef": 1e-4,
                        "group_lrp_regularizer_r": 2.0,
                        "group_lrp_regularizer_p": 1.0,
                        "group_lrp_is_embedding": False,
                        "keep_fraction": 0.02,
                        "training_steps": 500,
                        # "data_fraction": 1.0,
                        # "cached_eval": True,
                        "use_cosine_decay": True,
                        # "finetune_lr_multiplier": 1.0,
                        # "finetune_steps_multiplier": 1.0,
                        # ('', 'unit_vector', 'per_feature')
                        # "feature_normalization": "unit_vector", -> might not be necessary?
                        "log_freq": 50,
                        "target_size": 768,
                    }
                ),
            }
        ),
    }
)
