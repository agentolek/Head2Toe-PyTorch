from ml_collections import ConfigDict


output_size = 8

resnet50 = ConfigDict(
    {
        "target_size": 512,
        "keep_fraction": 0.005,
        "learning_rate": 0.1,
        "training_steps": 5000,
        "l1_regularizer": 0.001,
        "l2_regularizer": 0.001,
        "input_size": 240,
    }
)

vitB16 = ConfigDict(
    {
        "target_size": 768,
        "keep_fraction": 0.05,
        "learning_rate": 0.1,
        "training_steps": 5000,
        "l1_regularizer": 0.00001,
        "l2_regularizer": 0.00001,
        "input_size": 224,
    }
)
