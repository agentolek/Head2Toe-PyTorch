from ml_collections import ConfigDict


output_size = 6

resnet50 = ConfigDict(
    {
        "target_size": 8192,
        "keep_fraction": 0.2,
        "learning_rate": 0.01,
        "training_steps": 500,
        "l1_regularizer": 0.001,
        "l2_regularizer": 0.001,
        "input_size": 240,
    }
)

vitB16 = ConfigDict(
    {
        "target_size": 15360,
        "keep_fraction": 0.002,
        "learning_rate": 0.01,
        "training_steps": 500,
        "l1_regularizer": 0.001,
        "l2_regularizer": 0.001,
        "input_size": 224,
    }
)
