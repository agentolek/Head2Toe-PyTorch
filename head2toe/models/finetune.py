import torch
from torch import nn
import torchvision
from ml_collections import ConfigDict
from torchmetrics.classification import MulticlassAccuracy
from tqdm.auto import tqdm
import functools
from typing import Callable, TextIO
import datetime
from torch.utils.tensorboard.writer import SummaryWriter

# we're going to be doing ONE model for ONE backbone, only storing (???) multiple classifier heads.
VALID_OUTPUT_HEAD_TYPES = {"nohidden", "frozen", "trainable"}


class Finetune(nn.Module):
    """
    A basic implementation of finetune.
    Trains a linear classifier on top of the given features.
    """

    def __init__(
        self, config: ConfigDict, dataset_config: ConfigDict, *args, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self._backbone_config: ConfigDict = config.backbone
        self._model_config: ConfigDict = config
        self._dataset_config: ConfigDict = dataset_config
        self._GPU_setup(config)
        self._load_backbone()

    def _GPU_setup(self, config: ConfigDict) -> None:
        """
        Sets up model to cooperate with a GPU, if one is available.
        """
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
            raise NotImplementedError(f"Backbone name: {name} is not recognized!")

        if self._backbone_config.frozen:
            for param in model.parameters():
                param.requires_grad = False

        self.preprocess = weights.transforms()
        self.model: nn.Module = model
        self.backbone_name = name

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

    def _setup_head(self) -> None:
        """
        Replaces the model's existing head with a new linear classifier.

        Changes the model's head inplace in order to suit the dataset being processed.
        Also takes into consideration the output_head_type/output_head_zeroinit args.

        """
        extra_layer_info = self._dataset_config.output_head_type.split("_")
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
            output_size=self._dataset_config.output_size,
            hidden_layer_size=(
                extra_layer_info[1] if len(extra_layer_info) >= 2 else None
            ),
        )

        if self._dataset_config.output_head_zeroinit:
            # not sure if this makes sense, but this is how the og authors did it
            torch.nn.init.zeros_(head[0].weights)

        if self._backbone_config.name == "resnet50":
            self.model.fc = head
        elif self._backbone_config.name == "vitB16":
            self.model.heads = head

    def _setup_optimizer(self, optim_name: str, lr: float) -> torch.optim.Optimizer:
        """
        Creates and returns an Optimizer object based on the args given to the method.
        """
        if optim_name == "adam":
            optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        elif optim_name == "sgd":
            optimizer = torch.optim.SGD(self.parameters(), lr=lr)
        else:
            raise NotImplementedError(
                f"Optimizer with name: {optim_name} is not recognized!"
            )
        return optimizer

    def _calc_regularization(self, l1_lambda: float, l2_lambda: float) -> torch.Tensor:
        """
        Calculates both l1 and l2 regularization for all trainable parameters.
        """
        l1_norm: torch.Tensor = torch.Tensor([0]).to(self.device)
        l2_norm: torch.Tensor = torch.Tensor([0]).to(self.device)
        # if this isn't calculated with disabled autograd then it breaks???
        with torch.inference_mode():
            for param in self.parameters():
                if param.requires_grad:
                    l1_norm = l1_norm + torch.sum(torch.abs(param))
                    l2_norm = l2_norm + torch.sqrt(torch.sum(torch.abs(param) ** 2))
        return l1_lambda * l1_norm + l2_lambda * l2_norm

    def _train_step(
        self,
        data: tuple[torch.Tensor, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        accuracy_fn: Callable,
        regularization_fn: Callable,
        loss_fn=torch.nn.CrossEntropyLoss(),
    ) -> tuple[float, float]:
        """
        Take a single batch and do a backwards pass through it.
        """
        X, y = data
        X = X.to(self.device)
        y = y.to(self.device)

        y_logits: torch.Tensor = self.forward(X)
        y_preds = y_logits.argmax(dim=1)
        loss = loss_fn(y_logits, y) + regularization_fn().item()
        accuracy = accuracy_fn(y_preds, y)

        optimizer.zero_grad()
        loss.backward()

        optimizer.step()

        return (loss, accuracy)

    def eval_model(
        self,
        dataloader: torch.utils.data.DataLoader,
        accuracy_fn: Callable | None = None,
        loss_fn: Callable = torch.nn.CrossEntropyLoss(),
    ) -> tuple[float, float]:
        """
        Evaluate a model on a given dataset.

        Assumes that you either pass it a custom accuracy function or that
        self.finetune_optimize() was run beforehand.

        Args:
            dataloader (torch.utils.data.Dataloader): Dataloader containing the test dataset.
            accuracy_fn (Callable, optional): You can supply your own custom accuracy function. If not given,
                defaults to MulticlassAccuracy from torchmetrics.
            loss_fn (Callable, optional): You can pass a custom loss to be used for eval. If not given,
                defaults to torch.nn.CrossEntropyLoss().

        Returns:
            tuple[float, float]: Average loss and average accuracy over the entire dataloader.
        """
        self.eval()
        running_loss = 0
        running_acc = 0

        if not accuracy_fn:
            try:
                accuracy_fn = MulticlassAccuracy(
                    num_classes=self._dataset_config.output_size
                ).to(self.device)
            except KeyError:
                raise ValueError(
                    "Pass a custom accuracy_fn or run finetune_optimize beforehand!"
                )

        with torch.inference_mode():
            for X, y in dataloader:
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

    def _train_loop(
        self,
        optimizer: torch.optim.Optimizer,
        accuracy_fn: Callable,
        regularization_fn: Callable,
        test_dataloader: torch.utils.data.DataLoader | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        training_name: str = "training",
        test_name: str = "test",
    ) -> None:
        """
        Method called by the model in order to run the train loop.
        """
        step_count = 0
        self.to(self.device)  # This might not be necessary, but is here just in case
        learning_config = self._dataset_config.learning_params

        pbar = tqdm(total=learning_config.model_params.training_steps)
        while step_count < learning_config.model_params.training_steps:
            running_loss, running_acc = 0, 0
            self.train()
            data_samples = 0
            for _, data in enumerate(self.support_dataloader):
                loss, acc = self._train_step(
                    data=data,
                    optimizer=optimizer,
                    accuracy_fn=accuracy_fn,
                    regularization_fn=regularization_fn,
                )
                running_loss += loss * len(data[0])
                running_acc += acc * len(data[0])
                data_samples += len(data[0])

                step_count += 1
                pbar.update(1)

                if step_count % learning_config.log_freq == 0:
                    loss = running_loss / data_samples
                    acc = running_acc / data_samples
                    self.writer.add_scalar(f"{training_name} loss", loss, step_count)
                    self.writer.add_scalar(f"{training_name} accuracy", acc, step_count)
                    if test_dataloader is not None:
                        loss, acc = self.eval_model(test_dataloader)
                        self.writer.add_scalar(f"{test_name} accuracy", acc, step_count)
                        self.writer.add_scalar(f"{test_name} loss", loss, step_count)
                if step_count >= learning_config.model_params.training_steps:
                    break
            if scheduler is not None:
                scheduler.step()

        pbar.close()
        avg_loss = running_loss / data_samples
        avg_acc = running_acc / data_samples
        print(
            f"Steps taken: {step_count} Avg loss: {avg_loss:.4f} Avg acc: {avg_acc:.4f}"
        )

    def finetune_optimize(
        self,
        support_dataloader: torch.utils.data.DataLoader,
        writer: SummaryWriter,
        query_dataloader: torch.utils.data.DataLoader | None = None,
    ) -> None:
        """
        Train the model on a given dataset.

        This method creates a new classifier head on top of a pretrained backbone,
        sets up necessary elements based on the config, then proceeds to pass them on
        to the training loop.

        Args:
            support_dataloader (torch.utils.data.DataLoader): Dataloader containing training data.
            writer (SummaryWriter): Tensorboard writer used to log experiment data.
            query_dataloader (torch.utils.data.DataLoader, optional): Dataloader containing testing data.
                If given, evaluation on test data will be run every log_freq steps.
        """

        self.support_dataloader = support_dataloader
        self.writer = writer

        self._setup_head()
        learning_config = self._dataset_config.learning_params

        optimizer = self._setup_optimizer(
            optim_name=learning_config.optimizer,
            lr=learning_config.model_params.learning_rate,
        )
        if learning_config.use_cosine_decay:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=learning_config.model_params.learning_rate
            )
        else:
            scheduler = None

        accuracy_fn = MulticlassAccuracy(
            num_classes=self._dataset_config.output_size
        ).to(self.device)
        regularization_fn = functools.partial(
            self._calc_regularization,
            l1_lambda=learning_config.model_params.l1_regularizer,
            l2_lambda=learning_config.model_params.l2_regularizer,
        )

        print("Finetuning model...")

        self._train_loop(
            optimizer=optimizer,
            test_dataloader=query_dataloader,
            regularization_fn=regularization_fn,
            accuracy_fn=accuracy_fn,
            scheduler=scheduler,
        )
