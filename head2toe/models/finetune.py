import torch
from torch import nn
import torchvision
import torchinfo
from ml_collections import ConfigDict

config = ConfigDict(
    {
        "dataset": "data.caltech101",
        "backbone": ConfigDict(
            {"names": ["resnet50"], "input_sizes": [224], "output_sizes": [101]}
        ),
        "model_name": "finetune",
        "device": "cpu",  # TODO: this is temporary
        "learning": ConfigDict(
            {
                "optimizer": "adam",
                "lr": 0.01,
                "train_batch_size": 128,
                "eval_batch_size": 50,
            }
        ),
    }
)


class Finetune(nn.Module):
    """
    A basic implementation of finetune.
    Trains a linear classifier on top of the given featrues.
    """

    def __init__(self, config: ConfigDict, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._backbone_config = config.backbone
        self._learning_config = config.learning
        # TODO: add ability to work on multiple GPUs here?
        self._GPU_setup(config)
        self._load_backbone()

    def _GPU_setup(self, config: ConfigDict) -> None:
        self.device = config.device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass

    def _load_backbone(self):
        # This for some reason is able to load multiple backbones into a single model. Why?
        # Separate backbone for each input/output size combo.

        for i in range(self._backbone_config.names):
            name = self._backbone_config.names[i]
            if name == "resnet50":
                weights = torchvision.models.ResNet50_Weights.DEFAULT
                model: nn.Module = torchvision.models.resnet50(weights=weights).to(
                    self.device
                )
                for param in self.backbone.parameters():
                    param.requires_grad = False
                torchinfo.summary(
                    model,
                    input_size=(
                        1,
                        3,
                        self._backbone_config.input_sizes[i],
                        self._backbone_config.input_sizes[i],
                    ),
                    col_names=["input_size", "output_size", "num_params", "trainable"],
                    col_width=20,
                    row_settings=["var_names"],
                )
                model.fc = nn.Linear(
                    in_features=128, out_features=self._backbone_config.output_sizes[i]
                ).requires_grad_(True)
            else:
                # TODO: this should be moved to create_config or some such
                raise NotImplementedError(f"Backbone name: {name} is not recognized!")


"""
Add:
generate names for backbones
swap input sizes (maybe, don't think resnet 50 requires this)
save backbones to some sort of dict maybe?
"""

if __name__ == "__main__":
    model = Finetune(config)
