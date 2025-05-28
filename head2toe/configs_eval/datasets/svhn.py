from ml_collections import ConfigDict


resnet50 = ConfigDict({
    "target_size": 24576,
    "keep_fraction": 0.005,
    "learning_rate": 0.01,
    "training_steps": 500,
    "l1_regularizer": 0.00001,
    "l2_regularizer": 0.00001,
})

vitB16 = ConfigDict({
    "target_size": 32448,
    "keep_fraction": 0.005,
    "learning_rate": 0.01,
    "training_steps": 500,
    "l1_regularizer": 0.00001,
    "l2_regularizer": 0.00001,
})