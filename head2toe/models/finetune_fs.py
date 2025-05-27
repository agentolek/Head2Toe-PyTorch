from __future__ import annotations
from models.finetune import Finetune
from ml_collections import ConfigDict
import torch
from tqdm.auto import tqdm
import torch.nn as nn
from typing import List, Optional, Tuple
from torch import Tensor
import math


def get_fs_config():
    fs_config = ConfigDict(
        {
            "feature_selection": ConfigDict(
                {
                    # Following types exist: 'connectivity_mask',
                    # 'connectivity_l1', 'random', 'none', 'variance' and
                    # 'sklearn_x' where x in
                    # [chi2, f_classif, mutual_info_classif, trees]
                    "type": "random",
                    "fs_dataset": "",
                    "is_overwrite": False,
                    "average_over_k": 1,
                    "keep_fraction": 0.1,
                    "keep_fraction_offset": 0,
                    "mean_interpolation_coef": 0.0,
                    "learning_config_overwrite": ConfigDict(
                        {
                            "group_lrp_regularizer_coef": 1e-4,
                            "finetune_backbones": False,
                        }
                    ),
                }
            ),
        }
    )
    return fs_config


class FinetuneFS(Finetune):
    def __init__(self, config: ConfigDict, *args, **kwargs) -> None:
        super().__init__(config, *args, **kwargs)
        self.feature_vec = torch.empty(size=(0,), device=self.device)
        self.fs_head: nn.Module = None
        self.setup_done = False
        self.group_sizes: list[int] = []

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
                self.feature_vec = torch.empty(size=(0,), device=self.device)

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
                print(f"Loss for step {step_count + 1}: {loss:.6f}")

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

    # def _interpolate_scores_towards_mean(
    #     self, scores: Tensor, coef: float
    # ) -> Tuple[Tensor, List[Tensor]]:
    #     new_scores = []
    #     # TODO: remove mean_scores, maybe do transform inplace?
    #     mean_scores = []
    #     for c_scores in torch.split(scores, self.embedding_sizes):
    #         c_score_mean = torch.mean(c_scores)
    #         mean_scores.append(c_score_mean)
    #         c_scores = c_scores * (1 - coef) + c_score_mean * coef
    #         new_scores.append(c_scores)
    #     return torch.cat(new_scores, 0), mean_scores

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
            self.feature_vec = self.feature_vec = torch.empty(
                size=(0,), device=self.device
            )

        self.fs_head.register_forward_hook(_clear_feature_vec)

    adaptive_pools: dict[int, nn.Module] = {}

    def _create_feature_vec_resnet50(self, target_size: int):
        def add_to_feature_vec(
            module: nn.Module, input: torch.Tensor, output: torch.Tensor
        ) -> None:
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
                    self.add_module(
                        name=f"AdaptivePool2d-{tgt_size}", module=adaptive_layer
                    )
                    self.adaptive_pools[tgt_size] = adaptive_layer
                pooled_output = self.adaptive_pools[tgt_size](output)
            pooled_output = torch.flatten(pooled_output, start_dim=1)
            if not self.setup_done:
                self.group_sizes.append(pooled_output.shape[-1])
            # append its outputs to some tensor later serving as input for linear head
            self.feature_vec = torch.cat((self.feature_vec, pooled_output), dim=1)

        def add_to_feature_vec_2D(module, input, output) -> None:
            self.feature_vec = torch.cat((self.feature_vec, output), dim=1)
            if not self.setup_done:
                self.group_sizes.append(output.shape[-1])

        first_relu = True
        # add features from layers according to appendix C
        for module in self.model.modules():
            if isinstance(module, nn.MaxPool2d):
                module.register_forward_hook(add_to_feature_vec)
            elif isinstance(module, nn.AdaptiveAvgPool2d):
                # INFO: in the paper, the below line is used. But if so, then it is added twice
                # module.register_forward_pre_hook(add_to_feature_vec)
                module.register_forward_hook(add_to_feature_vec)
            elif isinstance(module, nn.ReLU):
                # add all but first ReLU
                if first_relu:
                    first_relu = False
                    continue
                module.register_forward_hook(add_to_feature_vec)
            elif isinstance(module, nn.Linear):
                module.register_forward_hook(add_to_feature_vec_2D)

    def _create_head_all_weights(self, target_size: int):
        # in resnet 50:
        #   sec 3.3, average pooling over non-overlapping patches, get target_size features per layer
        # in vit16b:
        if self.backbone_name == "resnet50":
            self._create_feature_vec_resnet50(target_size=target_size)
            self.fs_head = nn.LazyLinear(
                out_features=self.dataset_config.output_size, device=self.device
            )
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
            # self.fs_head.requires_grad_()
        else:
            raise NotImplementedError(
                f"Backbone named {self.backbone_name} isn't available!"
            )
        # TODO: add vit16B
        pass

    def _setup_head(self, dataset_config: ConfigDict) -> None:
        if self.backbone_name == "resnet50":
            learning_config = dataset_config.learning_params.resnet50
        elif self.backbone_name == "vitB16":
            learning_config = dataset_config.learning_params.vitB16
        else:
            raise NotImplementedError(
                f"Backbone named {self.backbone_name} isn't available!"
            )

        # KINDA WORKS
        self._create_head_all_weights(learning_config.target_size)

        # also KINDA WORKS, loss doesn't go down tho
        # self._train_feature_selection()

        # WORKS
        relevance_scores: torch.Tensor = self._compute_relevance_scores()

        # WORKS
        selected_indices = self._select_fraction(
            relevance_scores, learning_config.keep_fraction
        )

        # create new head which takes inputs from selected features
        self._create_head_on_features(selected_indices)
