from ml_collections import ConfigDict
import torch

_my_device = "cuda" if torch.cuda.is_available() else "cpu"

RESNET50LINEARCONFIG = ConfigDict(
    {
        "backbone": ConfigDict({"name": "resnet50", "frozen": True}),
        "model_name": "finetune",
        "device": _my_device,
        "input_size": 240,
    }
)
