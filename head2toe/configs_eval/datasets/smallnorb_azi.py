from ml_collections import ConfigDict


output_size = 18

resnet50 = ConfigDict(
    {
        "target_size": 24576,
        "keep_fraction": 0.005,
        "learning_rate": 0.01,
        "training_steps": 5000,
        "l1_regularizer": 0.00100,
        "l2_regularizer": 0.00100,
        "input_size": 240,
    }
)

vitB16 = ConfigDict(
    {
        "target_size": 32448,
        "keep_fraction": 0.005,
        "learning_rate": 0.01,
        "training_steps": 5000,
        "l1_regularizer": 0.00100,
        "l2_regularizer": 0.00100,
        "input_size": 224,
    }
)
