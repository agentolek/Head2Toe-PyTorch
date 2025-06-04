from ml_collections import ConfigDict
import torch

_my_device = "cuda" if torch.cuda.is_available() else "cpu"

VIT16BLINEARCONFIG = ConfigDict(
    {
        "backbone": ConfigDict({"name": "vitB16", "frozen": True}),
        "model_name": "finetune",
        "device": _my_device,
        "input_size": 224,
    }
)
