from ml_collections import ConfigDict


resnet50 = ConfigDict({
        "learning_rate": 0.01,
        "l1_regularizer": 0.00001,
        "l2_regularizer": 0.00001,
        "keep_fraction": 0.1,
        "training_steps": 5000,
        "target_size": 512,
    }
)

vitB16 = ConfigDict({
    "learning_rate": 0.01,
    "l1_regularizer": 0.00001,
    "l2_regularizer": 0.00001,
    "keep_fraction": 0.02,
    "training_steps": 500,
    "target_size": 768,
    }
)
