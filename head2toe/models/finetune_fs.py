from __future__ import annotations
from models.finetune import Finetune
from ml_collections import ConfigDict
import torch
from tqdm.auto import tqdm
import torch.nn as nn
from torch import Tensor
import math
from models.resnet50_example import create_computation_graph_resnet50
from typing import Callable


class FinetuneFS(Finetune):
    def __init__(self, config: ConfigDict, *args, **kwargs) -> None:
        super().__init__(config, *args, **kwargs)
        self.feature_vec = torch.empty(size=(0,), device=self.device)
        self.fs_head: nn.Module = None
        self.setup_done = False
        self.group_sizes: list[int] = []
        self.adaptive_pools: dict[str, nn.Module] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.model(x)
        if not self.fs_head:
            raise RuntimeError("FinetuneFS model must first be trained!")
        return self.fs_head(self.feature_vec)

    def _calc_group_lrp(self, coef: float, r: int, p: int):
        x: torch.Tensor = self.fs_head.weight
        if coef < 1e-07:
            return torch.tensor(0.0, dtype=x.dtype, device=x.device)
        axis = 1
        size_along_axis = x.shape[axis]
        if self.group_sizes:
            if sum(self.group_sizes) != size_along_axis:
                raise ValueError(
                    f"group_sizes {self.group_sizes} must sum to "
                    f"{size_along_axis} (got {sum(self.group_sizes)})"
                )
            splits = torch.split(x, self.group_sizes, dim=axis)
            # if the below two lines work, this whole shebang works
            group_norms = [g.reshape(-1).norm(p=r) for g in splits]
            penalty = torch.stack(group_norms).norm(p=p)
        else:
            inner = x.norm(p=r, dim=axis)
            penalty = inner.norm(p=p)
        return coef * penalty

    def _train_feature_selection(self) -> None:
        learning_config = self._get_learning_config(self.dataset_config)

        optimizer = self._setup_optimizer(
            optim_name="sgd", lr=learning_config.learning_rate
        )
        if learning_config.use_cosine_decay:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=learning_config.training_steps
            )
        else:
            scheduler = None

        step_count = 0
        pbar = tqdm(total=learning_config.training_steps + 1)
        while step_count < learning_config.training_steps:
            running_loss = 0
            self.train()
            for _, data in enumerate(self.support_dataloader):
                # TODO: this has to be moved somewhere else, or even better, don't use append, just reset data

                loss, _ = self._train_step(
                    data=data,
                    optimizer=optimizer,
                    accuracy_fn=lambda x, y: 0,
                    regularization_fn=lambda: self._calc_group_lrp(
                        coef=learning_config.group_lrp_regularizer_coef,
                        r=learning_config.group_lrp_regularizer_r,
                        p=learning_config.group_lrp_regularizer_p,
                    ),
                )
                running_loss += loss * len(data[0])

                step_count += 1
                pbar.update(1)

                if step_count >= learning_config.training_steps:
                    break
            if scheduler:
                scheduler.step()

            avg_loss = running_loss / len(self.support_dataloader.dataset)
            print(f"Steps taken: {step_count} Avg loss: {avg_loss:.6f}")

        pbar.close()

    def _compute_relevance_scores(self) -> Tensor:
        # TODO - potentially add other methods of feature selection
        # not sure what this is used for, it is described nowhere in the paper
        # uses connectivity_l2 in og code, which is this:
        # all_scores = tf.reduce_sum(weights**2, axis=1)
        return torch.sum(torch.square(self.fs_head.weight), dim=0)

    def _select_fraction(
        self,
        scores: Tensor,
        keep_fraction: float,
    ) -> Tensor:
        # TODO - currently missing keep_fraction_offset and interpolate_mean_coef
        num_kept = int(torch.numel(scores) * keep_fraction)
        _, indices = torch.topk(scores, k=num_kept, sorted=False)
        return indices

    def _create_head_on_features(self, selected_indices: Tensor) -> nn.Module:
        in_feature_size = len(selected_indices)
        self.fs_head = (
            nn.Linear(
                in_features=in_feature_size,
                out_features=self.dataset_config.output_size,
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
        first_relu = True
        # add features from layers according to appendix C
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
        calls = 0
        for name, module in self.model.named_modules():
            if isinstance(module, nn.MultiheadAttention):
                calls += 1
                module.register_forward_hook(hook3D)
            elif isinstance(module, nn.GELU):
                calls += 1
                module.register_forward_hook(hook3D)
            elif isinstance(module, nn.Linear) and name[-1] == "3":
                calls += 1
                module.register_forward_hook(hook3D)
            elif isinstance(module, nn.LayerNorm) and (
                name.endswith("ln") or name.endswith("ln_1")
            ):
                calls += 1
                module.register_forward_hook(hook3D)
            elif isinstance(module, nn.Linear) and name.endswith("head"):
                calls += 1
                module.register_forward_hook(hook2D)
            elif isinstance(module, nn.Conv2d):
                calls += 1
                module.register_forward_hook(hook4D)
        print(f"Layers added: {calls}")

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
            if not self.setup_done:
                self.group_sizes.append(output.shape[-1])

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
                if not self.setup_done and tgt_size not in self.adaptive_pools.keys():
                    # TODO - this could be pooling wrong dim and wrong tgt_size
                    adaptive_layer: nn.Module = (
                        nn.AdaptiveAvgPool1d(tgt_size)
                        .to(self.device)
                        .requires_grad_(False)
                    )
                    self.add_module(
                        name=f"AdaptivePool1d-{tgt_size}", module=adaptive_layer
                    )
                    self.adaptive_pools[f"AdaptivePool1d-{tgt_size}"] = adaptive_layer
                pooled_output = self.adaptive_pools[f"AdaptivePool1d-{tgt_size}"](
                    output.transpose(1, 2)
                )
            pooled_output = torch.flatten(pooled_output, start_dim=1)
            if not self.setup_done:
                self.group_sizes.append(pooled_output.shape[-1])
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
                if not self.setup_done and tgt_size not in self.adaptive_pools.keys():
                    adaptive_layer: nn.Module = (
                        nn.AdaptiveAvgPool2d(tgt_size)
                        .to(self.device)
                        .requires_grad_(False)
                    )
                    # not sure if this is necessary
                    self.add_module(
                        name=f"AdaptivePool2d-{tgt_size}", module=adaptive_layer
                    )
                    self.adaptive_pools[f"AdaptivePool2d-{tgt_size}"] = adaptive_layer
                pooled_output = self.adaptive_pools[f"AdaptivePool2d-{tgt_size}"](
                    output
                )
            pooled_output = torch.flatten(pooled_output, start_dim=1)
            if not self.setup_done:
                self.group_sizes.append(pooled_output.shape[-1])
            # append its outputs to tensor later serving as input for linear head
            self.feature_vec = torch.cat((self.feature_vec, pooled_output), dim=1)

        return _add_to_feature_vec_2D, _add_to_feature_vec_3D, _add_to_feature_vec_4D

    def _create_head_all_weights(self, target_size: int):
        def _clear_feature_vec(module=None, args=None, output=None):
            self.feature_vec = torch.empty(size=(0,), device=self.device)

        hook2D, hook3D, hook4D = self._setup_add_to_vec_methods(target_size=target_size)

        # The layers added are taken from Appendix C of the paper
        if self.backbone_name == "resnet50":
            self._create_feature_vec_resnet50(hook2D, hook4D)
        elif self.backbone_name == "vitB16":
            self._create_feature_vec_vitB16(hook2D, hook3D, hook4D)
        else:
            raise NotImplementedError(
                f"Backbone named {self.backbone_name} isn't available!"
            )
        self.fs_head = nn.LazyLinear(
            out_features=self.dataset_config.output_size, device=self.device
        )
        self.fs_head.register_forward_hook(_clear_feature_vec)
        # run dummy load for Lazy layer
        self.forward(
            torch.randn(
                size=(
                    self.dataset_config.learning_params.train_batch_size,
                    3,
                    self.dataset_config.input_size,
                    self.dataset_config.input_size,
                )
            )
        )
        self.setup_done = True

    def _setup_head(self, dataset_config: ConfigDict) -> None:
        if self.backbone_name == "resnet50":
            learning_config = dataset_config.learning_params.resnet50
        elif self.backbone_name == "vitB16":
            learning_config = dataset_config.learning_params.vitB16
        else:
            raise NotImplementedError(
                f"Backbone named {self.backbone_name} isn't available!"
            )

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
