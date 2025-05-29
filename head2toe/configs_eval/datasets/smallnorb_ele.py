from ml_collections import ConfigDict


output_size = 9

resnet50 = ConfigDict(
    {
        "target_size": 8192,
        "keep_fraction": 0.050,
        "learning_rate": 0.01,
        "training_steps": 5000,
        "l1_regularizer": 0.00100,
        "l2_regularizer": 0.00100,
        "input_size": 240,
    }
)


sNORB_Elev_vitB16 = ConfigDict(
    {
        "target_size": 15360,
        "keep_fraction": 0.020,
        "learning_rate": 0.01,
        "training_steps": 5000,
        "l1_regularizer": 0.00100,
        "l2_regularizer": 0.00100,
        "input_size": 224,
    }
)
