from ml_collections import ConfigDict


output_size = 37

resnet50 = ConfigDict(
    {
        "target_size": 8192,
        "keep_fraction": 0.020,
        "learning_rate": 0.01,
        "training_steps": 500,
        "l1_regularizer": 0.00001,
        "l2_regularizer": 0.00001,
        "input_size": 240,
    }
)

vitB16 = ConfigDict(
    {
        "target_size": 768,
        "keep_fraction": 0.020,
        "learning_rate": 0.01,
        "training_steps": 500,
        "l1_regularizer": 0.00001,
        "l2_regularizer": 0.00001,
        "input_size": 224,
    }
)
