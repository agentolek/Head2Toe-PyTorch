import torch
from torch import nn
import torch.utils.data.dataloader
import torchvision
import torchinfo
from ml_collections import ConfigDict
from torchmetrics import Accuracy
from tqdm.auto import tqdm

my_device = "cuda" if torch.cuda.is_available() else "cpu"
# a separate config dict for each dataset.
# we're going to be doing ONE model for ONE backbone, only storing (???) multiple classifier heads.
caltechconfig = ConfigDict(
    {
        "dataset": "data.caltech101",
        "input_size": 240,
        "output_size": 102,
        "learning_params": ConfigDict(
            {
                "resnet50": ConfigDict(
                    {
                        # TODO: some of these are backbone-independent and should be moved over
                        "optimizer": "adam",  # adadelta, adadelta_adaptive, sgd
                        "learning_rate": 0.1,
                        "grad_clip_value": -1.0,  # Applied if positive.
                        "l1_regularizer": 0.0,
                        "l2_regularizer": 0.0,
                        "group_lrp_regularizer_coef": 0.0,
                        "group_lrp_regularizer_r": 2.0,
                        "group_lrp_regularizer_p": 1.0,
                        "group_lrp_is_embedding": False,
                        "training_steps": 500,
                        "data_fraction": 1.0,
                        "cached_eval": True,
                        "use_cosine_decay": True,
                        "train_batch_size": 128,
                        "eval_batch_size": 50,
                        "finetune_backbones": False,
                        "finetune_lr_multiplier": 1.0,
                        "finetune_steps_multiplier": 1.0,
                        # ('', 'unit_vector', 'per_feature')
                        "feature_normalization": "unit_vector",
                        # nohidden, random_100, random_1000, trainable_100, trainable_1000
                        "output_head_type": "nohidden",
                        "output_head_zeroinit": False,
                        "log_freq": 50,
                    }
                )
            }
        ),
    }
)

modelconfig = ConfigDict(
    {
        "backbone": ConfigDict({"name": "resnet50", "frozen": True}),
        "model_name": "finetune",
        "device": my_device,
    }
)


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
        self._backbone_config = config.backbone
        # TODO: add ability to work on multiple GPUs here?
        self._GPU_setup(config)
        self._load_backbone()

    def _GPU_setup(self, config: ConfigDict) -> None:
        # TODO: add legitimate code here to support multi-GPU processing
        self.device = config.device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _load_backbone(self) -> None:
        name = self._backbone_config.name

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

    def _get_learning_config(self, dataset_config: ConfigDict) -> ConfigDict:
        """
        Gets appropriate learning config for our backbone from generic dataset config.
        """
        return dataset_config.learning_params.get(self._backbone_config.name)

    def _setup_head(self, dataset_config: ConfigDict) -> None:
        """
        Changes the model's head inplace in order to suit the dataset being processed.

        TODO: maybe add storing heads to this method?
        """
        if self._backbone_config.name == "resnet50":
            self.model.fc = nn.Linear(
                in_features=2048,
                out_features=dataset_config.output_size,
                device=self.device,
            ).requires_grad_()
        elif self._backbone_config.name == "vitB16":
            self.model.heads = nn.Linear(
                in_features=768,
                out_features=dataset_config.output_size,
                device=self.device,
            ).requires_grad_()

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

    def _train_step(
        self,
        data: tuple[torch.Tensor],
        optimizer: torch.optim.Optimizer,
        accuracy_fn,
        loss_fn=torch.nn.CrossEntropyLoss(),
        scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None,
    ) -> tuple[float, float]:
        # TODO: (and complete above type hints)
        X, y = data
        # TODO: These should be put to device as part of their transform during their dataset's creation
        X = X.to(self.device)
        y = y.to(self.device)

        y_logits: torch.Tensor = self.forward(X)
        y_preds = y_logits.argmax(dim=1)
        loss = loss_fn(y_logits, y)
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

        self.model.to(
            self.device
        )  # This might not be necessary, but is here just in case

        step_count = 0
        accuracy_fn = Accuracy("multiclass", num_classes=dataset_config.output_size).to(
            self.device
        )

        pbar = tqdm(total=learning_config.training_steps + 1)
        while step_count < learning_config.training_steps:
            running_loss, running_acc = 0, 0
            for _, data in enumerate(support_dataloader):
                self.train()
                loss, acc = self._train_step(
                    data=data,
                    optimizer=optimizer,
                    accuracy_fn=accuracy_fn,
                    scheduler=scheduler,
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


def get_test_data(path):
    weights = torchvision.models.ResNet50_Weights.DEFAULT

    data = torchvision.datasets.Flowers102(
        root=path, download=True, transform=weights.transforms()
    )
    train_data, test_data = torch.utils.data.random_split(data, [0.8, 0.2])
    # test_data = torchvision.datasets.Flowers102(
    #     root=path, download=True, train=False, transform=weights.transforms()
    # )
    train_dataloader = torch.utils.data.DataLoader(
        train_data, batch_size=32, shuffle=True
    )
    test_dataloader = torch.utils.data.DataLoader(
        test_data, batch_size=50, shuffle=True
    )
    print(len(train_data), len(test_data))
    return train_dataloader, test_dataloader


if __name__ == "__main__":
    model = Finetune(modelconfig)
    train_dataloader, test_dataloader = get_test_data(
        "/home/agentolek/ZPRP/zprp_25l/datasets/"
    )
    model.finetune_optimize(
        dataset_config=caltechconfig,
        support_dataloader=train_dataloader,
        query_dataloader=test_dataloader,
    )
    model.eval_model(test_dataloader)
