import torch
from torch import nn
import torchvision
from ml_collections import ConfigDict
from torchmetrics import Accuracy
from tqdm.auto import tqdm
import functools
from typing import Callable
import torchinfo

# we're going to be doing ONE model for ONE backbone, only storing (???) multiple classifier heads.
VALID_OUTPUT_HEAD_TYPES = {"nohidden", "frozen", "trainable"}


def display_params_fancy(model, input_size):
    torchinfo.summary(
        model,
        input_size=(
            1,
            3,
            input_size,
            input_size,
        ),
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"],
    )


class Finetune(nn.Module):
    """
    A basic implementation of finetune.
    Trains a linear classifier on top of the given features.
    """

    def __init__(self, config: ConfigDict, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._backbone_config: ConfigDict = config.backbone
        # TODO: add ability to work on multiple GPUs here?
        self._GPU_setup(config)
        self._load_backbone()

    def _GPU_setup(self, config: ConfigDict) -> None:
        # TODO: add legitimate code here to support multi-GPU processing
        self.device: str = config.device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _load_backbone(self) -> None:
        name: str = self._backbone_config.name

        if name == "resnet50":
            weights = torchvision.models.ResNet50_Weights.DEFAULT
            model = torchvision.models.resnet50(weights=weights).to(self.device)
        elif name == "vitB16":
            weights = torchvision.models.ViT_B_16_Weights.DEFAULT
            model = torchvision.models.vit_b_16(weights=weights).to(self.device)
        else:
            # TODO: this should be implemented in create_config or some such
            raise NotImplementedError(f"Backbone name: {name} is not recognized!")

        if self._backbone_config.frozen:
            for param in model.parameters():
                param.requires_grad = False

        self.preprocess = weights.transforms()
        self.model: nn.Module = model
        self.backbone_name = name

    def _get_learning_config(self, dataset_config: ConfigDict) -> ConfigDict:
        """
        Gets appropriate learning config for our backbone from generic dataset config.
        """
        return dataset_config.learning_params.get(self._backbone_config.name)

    def _create_head_layers(
        self,
        layer_type: str,
        in_feature_size: int,
        output_size: int,
        hidden_layer_size: int = None,
        *args,
        **kwargs,
    ) -> nn.Sequential:
        """
        Based on the information given as well as the model's backbone,
        creates a custom linear classifier which fits the given parameters.
        """
        if layer_type == "nohidden":
            head = nn.Sequential(
                nn.Linear(
                    in_features=in_feature_size,
                    out_features=output_size,
                    device=self.device,
                )
            ).requires_grad_()
        else:  # if frozen/trainable
            head = nn.Sequential(
                nn.Linear(
                    in_features=in_feature_size,
                    out_features=int(hidden_layer_size),
                    device=self.device,
                ).requires_grad_(layer_type == "trainable"),
                nn.ReLU(),
                nn.Linear(
                    in_features=int(hidden_layer_size),
                    out_features=output_size,
                    device=self.device,
                ).requires_grad_(),
            )
        # TODO: might need a .to(device)
        return head

    def _setup_head(self, dataset_config: ConfigDict) -> None:
        """
        Changes the model's head inplace in order to suit the dataset being processed.
        Also takes into consideration the output_head_type/output_head_zeroinit args.

        TODO: maybe add storing heads to this method?
        TODO: this will throw out random errors if given a string with no hidden size when it's needed
        """
        extra_layer_info = dataset_config.output_head_type.split("_")
        if extra_layer_info[0] not in VALID_OUTPUT_HEAD_TYPES:
            raise NotImplementedError(
                f"Output head type {extra_layer_info[0]} is not allowed!"
            )

        if self.backbone_name == "resnet50":
            in_feature_size = 2048
        elif self.backbone_name == "vitB16":
            in_feature_size = 768

        head = self._create_head_layers(
            layer_type=extra_layer_info[0],
            in_feature_size=in_feature_size,
            output_size=dataset_config.output_size,
            hidden_layer_size=(
                extra_layer_info[1] if len(extra_layer_info) >= 2 else None
            ),
        )

        if dataset_config.output_head_zeroinit:
            # not sure if this makes sense, but this is how the og authors did it
            torch.nn.init.zeros_(head[0].weights)

        if self._backbone_config.name == "resnet50":
            self.model.fc = head
        elif self._backbone_config.name == "vitB16":
            self.model.heads = head

    def _setup_optimizer(self, learning_config: ConfigDict) -> torch.optim.Optimizer:
        learning_rate = learning_config.learning_rate

        optimizer = learning_config.optimizer
        if optimizer == "adam":
            optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        elif optimizer == "sgd":
            optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate)
        else:
            raise NotImplementedError(
                f"Optimizer with name: {optimizer} is not recognized!"
            )
        return optimizer

    def _calc_regularization(self, l1_lambda: float, l2_lambda: float) -> float:
        """
        Calculates both l1 and l2 regularization for all trainable parameters.
        """
        l1_norm: float = 0
        l2_norm: float = 0
        for param in self.model.parameters():
            if param.requires_grad:
                l1_norm += torch.sum(param.abs())
                l2_norm += torch.sqrt(torch.sum(param.abs() ** 2))
        return l1_lambda * l1_norm + l2_lambda * l2_norm

    def _train_step(
        self,
        data: tuple[torch.Tensor],
        optimizer: torch.optim.Optimizer,
        accuracy_fn: Callable,
        regularization_fn: Callable,
        loss_fn=torch.nn.CrossEntropyLoss(),
    ) -> tuple[float, float]:
        # TODO: (and complete above type hints)
        X, y = data
        # TODO: These should be put to device as part of their transform during their dataset's creation
        X = X.to(self.device)
        y = y.to(self.device)

        y_logits: torch.Tensor = self.forward(X)
        y_preds = y_logits.argmax(dim=1)
        loss = loss_fn(y_logits, y) + regularization_fn()
        accuracy = accuracy_fn(y_preds, y)

        optimizer.zero_grad()
        loss.backward()

        optimizer.step()

        return (loss, accuracy)

    def eval_model(
        self,
        dataloader: torch.utils.data.DataLoader,
        accuracy_fn=None,
        loss_fn=torch.nn.CrossEntropyLoss(),
    ) -> tuple[float, float]:
        self.eval()
        running_loss = 0
        running_acc = 0
        if not accuracy_fn:
            # TODO: this should be changed to reflect size of final layer?
            accuracy_fn = Accuracy(
                "multiclass", num_classes=len(dataloader.dataset.classes)
            ).to(self.device)

        with torch.inference_mode():
            for X, y in dataloader:
                # TODO: These should be put to device as part of their transform during their dataset's creation
                X = X.to(self.device)
                y = y.to(self.device)

                y_logits = self.forward(X)

                loss = loss_fn(y_logits, y)
                acc = accuracy_fn(y_logits.argmax(dim=1), y)

                running_loss += loss * len(y)
                running_acc += acc * len(y)

        avg_loss = running_loss / len(dataloader.dataset)
        avg_acc = running_acc / len(dataloader.dataset)
        return (avg_loss, avg_acc)

    def finetune_optimize(
        self,
        support_dataloader: torch.utils.data.DataLoader,
        dataset_config: ConfigDict,
        query_dataloader: torch.utils.data.DataLoader,
    ) -> None:
        """
        Method to tune model by retraining its linear classifier head.

        ATM, we assume that the Dataloader contains already prepared data!!!
        """

        # TODO: please remove these 3 lines
        self.support_dataloader = support_dataloader
        self.dataset_config = dataset_config
        self.query_dataloader = query_dataloader

        self._setup_head(dataset_config)
        learning_config = self._get_learning_config(dataset_config)

        optimizer = self._setup_optimizer(learning_config)
        if learning_config.use_cosine_decay:
            # TODO: this might not work the same as in the paper, where they use:
            # learning_rate = tf.keras.experimental.CosineDecay(
            #    learning_rate, learning_config.training_steps
            # )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=learning_config.learning_rate
            )
        else:
            scheduler = None

        self.model.to(
            self.device
        )  # This might not be necessary, but is here just in case

        step_count = 0
        accuracy_fn = Accuracy("multiclass", num_classes=dataset_config.output_size).to(
            self.device
        )
        regularization_fn = functools.partial(
            self._calc_regularization,
            l1_lambda=learning_config.l1_regularizer,
            l2_lambda=learning_config.l2_regularizer,
        )

        pbar = tqdm(total=learning_config.training_steps + 1)
        while step_count < learning_config.training_steps:
            running_loss, running_acc = 0, 0
            self.train()
            for _, data in enumerate(support_dataloader):
                loss, acc = self._train_step(
                    data=data,
                    optimizer=optimizer,
                    accuracy_fn=accuracy_fn,
                    regularization_fn=regularization_fn,
                )
                running_loss += loss * len(data[0])
                running_acc += acc * len(data[0])

                step_count += 1
                pbar.update(1)

                if step_count >= learning_config.training_steps:
                    break
            if scheduler:
                scheduler.step()

            avg_loss = running_loss / len(support_dataloader.dataset)
            avg_acc = running_acc / len(support_dataloader.dataset)
            print(
                f"Steps taken: {step_count} Avg loss: {avg_loss:.2f} Avg acc: {avg_acc:.2f}"
            )

        pbar.close()
