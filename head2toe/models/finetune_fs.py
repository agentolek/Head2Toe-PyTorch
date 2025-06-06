from __future__ import annotations
from head2toe.models.finetune import Finetune
from ml_collections import ConfigDict
import torch
import torch.nn as nn
from torch import Tensor
import math
from typing import Callable
from torchmetrics.classification import MulticlassAccuracy
from torch.utils.tensorboard.writer import SummaryWriter
import functools


class FinetuneFS(Finetune):
    """
    A model which uses the head2toe method to learn to classify images from another domain.

    This class extends the original Finetune class by overriding the _setup_head()
    method in order to create its own custom classifier head.
    This model MUST first be trained using finetune_optimize().
    To evaluate, use model_eval() method.

    Attributes:
        feature_vec (torch.Tensor): Vector composed of all selected features for new
            classifier head.
        fs_head (torch.nn.Module): New linear head. Initialized as None.
        _setup_done (bool): Initialized as False, set to True after fs_head setup is fully
            completed. Used to make sure some actions are only done during setup.
        _group_sizes (list[int]): Used by the class to determine which features in vector come
            from which layer. Needed to calculate group LRP regularization.
        _adaptive_pools (dict[str, nn.Module]): Internal dict, used to get layers which
            pool features from selected layers in backbone.
    """

    def __init__(
        self,
        config: ConfigDict,
        dataset_config: ConfigDict,
        writer: SummaryWriter | None = None,
        *args,
        **kwargs,
    ) -> None:
        """
        Initializes FinetuneFS with the given parameters.

        Args:
            model_config (ConfigDict): This is the config for the model.
                Contains information regarding backbone, device, input_size.
            dataset_config (ConfigDict): Contains all the information regarding i.e.
                training hyperparameters
            writer (SummaryWriter, optional): If given, this writer will be used to create
                logs from experiments ran using this model. If None, no logs will be created.
        """
        super().__init__(config, dataset_config, writer, *args, **kwargs)
        self.feature_vec = torch.empty(size=(0,), device=self.device)
        self.fs_head: nn.Module = None
        self._setup_done = False
        self._group_sizes: list[int] = []
        self._adaptive_pools: dict[str, nn.Module] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.model(x)
        if self.fs_head is None:
            raise RuntimeError(
                "You must first use finetune_optimize() in FinetuneFS model!"
            )
        return self.fs_head(self.feature_vec)

    def _calc_group_lrp(self, coef: float, r: int, p: int):
        """
        Calculates group LRP loss for new linear head.
        """
        x: torch.Tensor = self.fs_head.weight
        if coef < 1e-07:
            return torch.tensor(0.0, dtype=x.dtype, device=x.device)
        axis = 1
        size_along_axis = x.shape[axis]
        if self._group_sizes:
            if sum(self._group_sizes) != size_along_axis:
                raise ValueError(
                    f"group_sizes {self._group_sizes} must sum to "
                    f"{size_along_axis} (got {sum(self._group_sizes)})"
                )
            splits = torch.split(x, self._group_sizes, dim=axis)
            group_norms = [g.reshape(-1).norm(p=r) for g in splits]
            penalty = torch.stack(group_norms).norm(p=p)
        else:
            inner = x.norm(p=r, dim=axis)
            penalty = inner.norm(p=p)
        return coef * penalty

    def _train_feature_selection(self) -> None:
        """
        Sets up train_loop args in order to determine which features most influence
        the model's final prediction, then passes them to train_loop.
        """
        learning_config = self._dataset_config.learning_params

        optimizer = self._setup_optimizer(
            optim_name="sgd", lr=learning_config.model_params.learning_rate
        )
        if learning_config.use_cosine_decay:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=learning_config.model_params.training_steps
            )
        else:
            scheduler = None

        accuracy_fn = MulticlassAccuracy(
            num_classes=self._dataset_config.output_size
        ).to(self.device)

        regularization_fn = functools.partial(
            self._calc_group_lrp,
            coef=learning_config.group_lrp_regularizer_coef,
            r=learning_config.group_lrp_regularizer_r,
            p=learning_config.group_lrp_regularizer_p,
        )

        # TODO: this currently takes self._train_dataloader in a really ugly way
        self._train_loop(
            optimizer=optimizer,
            regularization_fn=regularization_fn,
            train_dataloader=self._train_dataloader,
            accuracy_fn=accuracy_fn,
            scheduler=scheduler,
            training_name="feature_select",
        )

    def _compute_relevance_scores(self) -> Tensor:
        """
        Calcs scores for each feature by summing the squares of each weight
        which multiplies the feature's value.
        """
        return torch.sum(torch.square(self.fs_head.weight), dim=0)

    def _select_fraction(
        self,
        scores: Tensor,
        keep_fraction: float,
    ) -> Tensor:
        """
        Selects a certain number of indices with top values
        from given tensor and returns those indices.
        """
        num_kept = int(torch.numel(scores) * keep_fraction)
        _, indices = torch.topk(scores, k=num_kept, sorted=False)
        return indices

    def _create_head_on_features(self, selected_indices: Tensor) -> nn.Module:
        """
        Creates a new linear head which takes selected_indices as inputs.
        """
        in_feature_size = len(selected_indices)
        self.fs_head = (
            nn.Linear(
                in_features=in_feature_size,
                out_features=self._dataset_config.output_size,
            )
            .to(self.device)
            .requires_grad_(True)
        )

        def _get_features(module, input):
            tmp = tuple([input[0][:, selected_indices]])
            return tmp

        self.fs_head.register_forward_pre_hook(_get_features)

        def _clear_feature_vec(module, args, output):
            self.feature_vec = torch.empty(size=(0,), device=self.device)

        self.fs_head.register_forward_hook(_clear_feature_vec)

    def _create_feature_vec_resnet50(self, hook2D: Callable, hook4D: Callable) -> None:
        """
        Add add_to_feature_vec hooks to proper layers from resnet50 backbone.
        Based off of appendix C from original paper.
        """
        first_relu = True
        for module in self.model.modules():
            if isinstance(module, nn.MaxPool2d):
                module.register_forward_hook(hook=hook4D)
            elif isinstance(module, nn.AdaptiveAvgPool2d):
                # INFO: in the paper, the below line is used. But if so, then these features are added twice
                # module.register_forward_pre_hook(add_to_feature_vec)
                module.register_forward_hook(hook=hook4D)
            elif isinstance(module, nn.ReLU):
                # add all but first ReLU
                if first_relu:
                    first_relu = False
                    continue
                module.register_forward_hook(hook=hook4D)
            elif isinstance(module, nn.Linear):
                module.register_forward_hook(hook=hook2D)

    def _create_feature_vec_vitB16(
        self, hook2D: Callable, hook3D: Callable, hook4D: Callable
    ) -> None:
        """
        Add add_to_feature_vec hooks to proper layers from vitB16 backbone.
        Based off of appendix C from original paper.
        """
        for name, module in self.model.named_modules():
            if isinstance(module, nn.MultiheadAttention):
                module.register_forward_hook(hook3D)
            elif isinstance(module, nn.GELU):
                module.register_forward_hook(hook3D)
            # name[-1] == "3" is used to only take Linear layers with no GELU afterwards
            elif isinstance(module, nn.Linear) and name[-1] == "3":
                module.register_forward_hook(hook3D)
            # name is used to not take LayerNorm right before MLP in block
            elif isinstance(module, nn.LayerNorm) and (
                name.endswith("ln") or name.endswith("ln_1")
            ):
                module.register_forward_hook(hook3D)
            elif isinstance(module, nn.Linear) and name.endswith("head"):
                module.register_forward_hook(hook2D)
            elif isinstance(module, nn.Conv2d):
                module.register_forward_hook(hook4D)

    def _setup_add_to_vec_methods(self, target_size: int) -> tuple[Callable]:
        """
        Creates all hooks needed to intercept intermediate layer outputs.
        """

        def _add_to_feature_vec_2D(
            module: nn.Module, args, output: torch.Tensor
        ) -> None:
            """
            Forward hook used to add a layer's output to self.feature_vec.
            Works if the output is a 2D tensor.
            """
            self.feature_vec = torch.cat((self.feature_vec, output), dim=1)
            if not self._setup_done:
                self._group_sizes.append(output.shape[-1])

        def _add_to_feature_vec_3D(
            module: nn.Module, args, output: tuple[torch.Tensor] | torch.Tensor
        ) -> None:
            """
            Forward hook used to add a layer's output to self.feature_vec.
            Works if the output is a 3D tensor.
            """
            if isinstance(output, tuple):
                # MultiHeadAttention packs output into a tuple
                output = output[0]
            _, n_token, channels = output.shape
            tgt_size = target_size // channels
            if tgt_size == 0:
                # use global pool if too many channels
                pooled_output = torch.mean(output, dim=1)
            else:
                if not self._setup_done and tgt_size not in self._adaptive_pools.keys():
                    adaptive_layer: nn.Module = (
                        nn.AdaptiveAvgPool1d(tgt_size)
                        .to(self.device)
                        .requires_grad_(False)
                    )
                    self.add_module(
                        name=f"AdaptivePool1d-{tgt_size}", module=adaptive_layer
                    )
                    self._adaptive_pools[f"AdaptivePool1d-{tgt_size}"] = adaptive_layer
                pooled_output = self._adaptive_pools[f"AdaptivePool1d-{tgt_size}"](
                    output.transpose(1, 2)
                )
            pooled_output = torch.flatten(pooled_output, start_dim=1)
            if not self._setup_done:
                self._group_sizes.append(pooled_output.shape[-1])
            self.feature_vec = torch.cat((self.feature_vec, pooled_output), dim=1)

        def _add_to_feature_vec_4D(
            module: nn.Module, args, output: torch.Tensor
        ) -> None:
            """
            Forward hook used to add a layer's output to self.feature_vec.
            Works if the output is a 4D tensor.
            """
            channels = output.shape[1]
            tgt_size = int(math.sqrt(target_size // channels))
            if tgt_size == 0:
                # use global pool if too many channels
                pooled_output = torch.mean(output, dim=(2, 3))
            else:
                # create AdaptivePool for tgt_size if it doesn't exist yet
                if not self._setup_done and tgt_size not in self._adaptive_pools.keys():
                    adaptive_layer: nn.Module = (
                        nn.AdaptiveAvgPool2d(tgt_size)
                        .to(self.device)
                        .requires_grad_(False)
                    )
                    # not sure if this is necessary
                    self.add_module(
                        name=f"AdaptivePool2d-{tgt_size}", module=adaptive_layer
                    )
                    self._adaptive_pools[f"AdaptivePool2d-{tgt_size}"] = adaptive_layer
                pooled_output = self._adaptive_pools[f"AdaptivePool2d-{tgt_size}"](
                    output
                )
            pooled_output = torch.flatten(pooled_output, start_dim=1)
            if not self._setup_done:
                self._group_sizes.append(pooled_output.shape[-1])
            # append its outputs to tensor later serving as input for linear head
            self.feature_vec = torch.cat((self.feature_vec, pooled_output), dim=1)

        return _add_to_feature_vec_2D, _add_to_feature_vec_3D, _add_to_feature_vec_4D

    def _create_head_all_weights(self, target_size: int):
        """
        Creates head on pooled values from multiple layers of the backbone.

        The pooled values must first be condensed into a feature_vec, then a head is
        created on top of this and initialized.
        """

        def _clear_feature_vec(module=None, args=None, output=None):
            self.feature_vec = torch.empty(size=(0,), device=self.device)

        hook2D, hook3D, hook4D = self._setup_add_to_vec_methods(target_size=target_size)

        # The layers added are taken from Appendix C of the paper
        if self._backbone_config.name == "resnet50":
            self._create_feature_vec_resnet50(hook2D, hook4D)
        elif self._backbone_config.name == "vitB16":
            self._create_feature_vec_vitB16(hook2D, hook3D, hook4D)
        else:
            raise NotImplementedError(
                f"Backbone named {self._backbone_config.name} isn't available!"
            )
        self.fs_head = nn.LazyLinear(
            out_features=self._dataset_config.output_size, device=self.device
        )
        self.fs_head.register_forward_hook(_clear_feature_vec)
        # run dummy load for Lazy layer
        self.forward(
            torch.randn(
                size=(
                    self._dataset_config.learning_params.train_batch_size,
                    3,
                    self._model_config.input_size,
                    self._model_config.input_size,
                ),
                device=self.device,
            )
        )
        # mark setup as done, model can now be run
        self._setup_done = True

    def _setup_head(self) -> None:
        """
        Replaces the model's existing head with a linear head trained on
        a selection of features.

        How it works:
            1. Create new head on pooled weights from multiple layers of backbone.
            2. Train the weights of this head.
            3. Calculate a score for each feature.
            4. Select features with the highest scores to be used by the final head.
            5. Create final head which uses only the selected features.
        """
        learning_config = self._dataset_config.learning_params.model_params

        # WORKS
        self._create_head_all_weights(learning_config.target_size)

        # WORKS
        self._train_feature_selection()

        # WORKS
        relevance_scores: torch.Tensor = self._compute_relevance_scores()

        # WORKS
        selected_indices = self._select_fraction(
            relevance_scores, learning_config.keep_fraction
        )

        # WORKS
        self._create_head_on_features(selected_indices)
