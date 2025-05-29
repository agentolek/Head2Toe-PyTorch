from ml_collections import ConfigDict


output_size = 102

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
