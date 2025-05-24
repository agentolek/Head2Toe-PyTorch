from __future__ import annotations
from models.finetune import Finetune
from ml_collections import ConfigDict
from sklearn import ensemble as skens
from sklearn import feature_selection as skfs
import torch
from torchmetrics import Accuracy
from tqdm.auto import tqdm
import torch.nn as nn
from typing import List, Optional, Tuple, Union
from torch import Tensor
from torch.utils.data import DataLoader
import copy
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


# TODO: does this have to be a separate module? It was a module in og code cause that's how TF works,
# unsure if we need to keep it that way
# UPDATE - this definitely shouldn't be a separate class, let alone a module
class GroupLRP(nn.Module):
    def __init__(
        self,
        coef: float = 0.0,
        r: Union[float, str] = 2,
        p: Union[float, str] = 1,
        group_sizes: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        self.coef = float(coef)
        self.r = float(r) if r != "inf" else float("inf")
        self.p = float(p) if p != "inf" else float("inf")
        self.group_sizes = group_sizes

    def forward(self, x: Tensor) -> Tensor:
        if self.coef == 0.0:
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
            group_norms = [g.reshape(-1).norm(p=self.r) for g in splits]
            penalty = torch.stack(group_norms).norm(p=self.p)
        else:
            inner = x.norm(p=self.r, dim=axis)
            penalty = inner.norm(p=self.p)
        return self.coef * penalty


class AllWeightHead(nn.Module):
    def __init__(
        self,
        finetune_fs: FinetuneFS,
        output_size: int,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.finetune_fs = finetune_fs
        self.output_size = output_size

    def _create_linear(self) -> None:
        self.linear = nn.Linear(
            in_features=self.finetune_fs.feature_vec.shape[1],
            out_features=self.output_size,
            device=self.finetune_fs.device,
        )

    def forward(self, _: torch.Tensor):
        # "lazy load" head so that size is automatically calculated
        if not hasattr(self, "linear"):
            self._create_linear()

        output = self.linear(self.finetune_fs.feature_vec)
        self.finetune_fs.feature_vec = torch.empty(
            size=(0,), device=self.finetune_fs.device
        )
        return output


class FinetuneFS(Finetune):
    def __init__(self, config: ConfigDict, *args, **kwargs) -> None:
        super().__init__(config, *args, **kwargs)
        self.feature_vec = torch.empty(size=(0,), device=self.device)

    def _get_embedding_sizes(self) -> List[int]:
        if self.backbone_name == "resnet50":
            return [2048]
        elif self.backbone_name == "vitB16":
            return [768]
        else:
            raise NotImplementedError(f"Backbone {self.backbone_name} not supported!")

    def regularization_fn(self, learning_config, group_lrp) -> Tensor:
        l1_l2 = self._calc_regularization(
            learning_config.l1_regularizer, learning_config.l2_regularizer
        )
        if hasattr(self.model, "fc"):
            modules = self.model.fc.modules()
        elif hasattr(self.model, "heads"):
            modules = self.model.heads.modules()

        # I'm assuming this works, but could probably be refactored to look prettier
        head_weights = None
        for module in modules:
            if isinstance(module, nn.Linear):
                head_weights = module.weight
                break
        if head_weights is None:
            raise ValueError("No Linear layer with weights found in model head.")
        lrp_penalty = group_lrp(head_weights)
        return l1_l2 + lrp_penalty

    def _train_feature_selection(self) -> None:
        name = self.backbone_name
        learning_config = getattr(self.dataset_config.learning_params, name)

        # unsure if this is used during FS training, need to check with OG code
        if learning_config.use_cosine_decay:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=learning_config.training_steps
            )
        else:
            scheduler = None

        # is this necessary - I think only loss matters for FS selection, but I could be mistaken
        accuracy_fn = Accuracy(
            "multiclass", num_classes=self.dataset_config.output_size
        )

        # czy te embeddingi nam są do czegoś potrzebne?
        group_sizes = (
            self.embedding_sizes if learning_config.group_lrp_is_embedding else None
        )
        group_lrp = GroupLRP(
            coef=learning_config.group_lrp_regularizer_coef,
            r=learning_config.group_lrp_regularizer_r,
            p=learning_config.group_lrp_regularizer_p,
            group_sizes=group_sizes,
        )

        self.model.to(
            self.device
        )  # This might not be necessary, but is here just in case

        step_count = 0
        pbar = tqdm(total=learning_config.training_steps + 1)
        while step_count < learning_config.training_steps:
            running_loss, running_acc = 0, 0
            self.train()
            for _, data in enumerate(self.support_dataloader):
                loss, acc = self._train_step(
                    data=data,
                    optimizer=optimizer,
                    accuracy_fn=accuracy_fn,
                    regularization_fn=lambda: self.regularization_fn(
                        learning_config, group_lrp
                    ),
                )
                running_loss += loss * len(data[0])
                running_acc += acc * len(data[0])

                step_count += 1
                pbar.update(1)

                if step_count >= learning_config.training_steps:
                    break
            if scheduler:
                scheduler.step()

            avg_loss = running_loss / len(self.support_dataloader.dataset)
            avg_acc = running_acc / len(self.support_dataloader.dataset)
            print(
                f"Steps taken: {step_count} Avg loss: "
                f"{avg_loss:.2f} Avg acc: {avg_acc:.2f}"
            )

        pbar.close()

    def _embed_batch(self, x: Tensor, is_training: bool = False) -> List[Tensor]:
        # this returns model output, wrapped if necessary
        output_backbone = self.model(x)
        if isinstance(output_backbone, list):
            return output_backbone
        else:
            return [output_backbone]

    def _embed_dataset(self, dataloader: DataLoader) -> Tuple[List[Tensor], Tensor]:
        # batch_embedding_lists = prediction vectors for all members of dataset
        # TODO: so this should def be run with torch.inference_mode()
        batch_embedding_lists: List[
            List[Tensor]
        ] = []  # shape [nr_batches, 1, batch_size, nr_classes], last batch will be misshaped
        labels: List[Tensor] = []
        for x, y in dataloader:
            labels.append(y)
            batch_embedding_lists.append(self._embed_batch(x))
        labels: Tensor = torch.concat(labels, axis=0)  # shape [len(dataset)]
        output_embeddings = []  # shape = [len(dataset), nr_classes]
        for i in range(len(batch_embedding_lists[0])):
            embedding_i = [batch[i] for batch in batch_embedding_lists]
            output_embeddings.append(torch.concat(embedding_i, axis=0))
        return output_embeddings, labels

    def _compute_relevance_scores(self, fs_config: ConfigDict) -> Tensor:
        embeddings, labels = self._embed_dataset(self.support_dataloader)
        concat_embeddings = torch.cat(embeddings, dim=-1)
        if fs_config.type == "random":
            all_scores = torch.randn(
                concat_embeddings.shape[1]
            )  # returns scores in the shape = [nr_classes] ???

        elif fs_config.type.startswith("variance"):
            all_scores = torch.std(concat_embeddings, dim=0)

        elif fs_config.type.startswith("sklearn"):
            embeddings_np = concat_embeddings.cpu().numpy()
            labels_np = labels.cpu().numpy()
            f_name = "_".join(fs_config.type.strip().split("_")[1:])
            if f_name == "trees":
                clf = skens.ExtraTreesClassifier(n_estimators=50)
                clf.fit(embeddings_np, labels_np)
                all_scores = torch.tensor(clf.feature_importances_)
            else:
                score_fn = getattr(skfs, f_name)
                selector = skfs.SelectPercentile(score_fn)
                selector.fit(embeddings_np, labels_np)
                all_scores = torch.tensor(selector.scores_)
        elif fs_config.type.startswith("connectivity"):
            new_config = copy.deepcopy(fs_config)
            new_config.feature_selection.type = "none"
            if new_config.feature_selection.is_overwrite:
                fs_config = new_config.feature_selection
                overwrite_dict = fs_config.learning_config_overwrite
                for k, v in overwrite_dict.items():
                    setattr(new_config, k, v)
            output_head = self._optimize_finetune(
                new_config, self.support_dataloader, None, return_output_head=True
            )
            weights = output_head.layers[0].kernel

            if fs_config.type == "connectivity_l1":
                all_scores = torch.sum(torch.abs(weights), dim=1)
            elif fs_config.type == "connectivity_l2layer":
                if fs_config.group_lrp_is_embedding:
                    new_scores = []
                    for group in torch.split(weights, self.embedding_sizes, dim=0):
                        score = torch.linalg.norm(group, ord=2, dim=1)
                        group_norm = torch.linalg.norm(
                            torch.reshape(group, [-1]), ord=2
                        )
                        new_scores.append(torch.ones_like(score) * group_norm)
                    all_scores = torch.cat(new_scores, 0)
                else:
                    all_scores = torch.linalg.norm(weights, ord=2, dim=1)
                    new_scores = [
                        torch.ones_like(score) * torch.mean(score)
                        for score in torch.split(all_scores, self.embedding_sizes)
                    ]
                    all_scores = torch.cat(new_scores, 0)
            elif fs_config.type == "connectivity_l2":
                all_scores = torch.sum(weights**2, dim=1)
            elif fs_config.type == "connectivity_linf":
                all_scores, _ = torch.max(torch.abs(weights), dim=1)
            else:
                raise ValueError(f"config_fs.type: {fs_config.type} not valid")
            del output_head, weights
        else:
            raise ValueError(f"Unknown FS type: {fs_config.type}")
        return all_scores

    def _select_fraction(
        self,
        scores: Tensor,
        keep_fraction: float,
        keep_fraction_offset: int,
        mean_interpolation_coef: float = 0,
    ) -> Tensor:
        n_kept = keep_fraction_offset + int(torch.numel(scores) * keep_fraction)
        if mean_interpolation_coef > 0:
            scores, _ = self._interpolate_scores_towards_mean(
                scores, mean_interpolation_coef
            )
        _, sorted_indices = torch.topk(scores, k=n_kept)
        return sorted_indices[
            keep_fraction_offset:
        ]  # I'm assuming this should be slices, but not sure

    def _interpolate_scores_towards_mean(
        self, scores: Tensor, coef: float
    ) -> Tuple[Tensor, List[Tensor]]:
        new_scores = []
        # TODO: remove mean_scores, maybe do transform inplace?
        mean_scores = []
        for c_scores in torch.split(scores, self.embedding_sizes):
            c_score_mean = torch.mean(c_scores)
            mean_scores.append(c_score_mean)
            c_scores = c_scores * (1 - coef) + c_score_mean * coef
            new_scores.append(c_scores)
        return torch.cat(new_scores, 0), mean_scores

    def _broadcast_indices(self, kept_indices_all: Tensor) -> List[Tensor]:
        start_index = 0
        selected_feature_indices = []
        for embedding_size in self.embedding_sizes:
            end_index = start_index + embedding_size
            kept_indices = torch.masked_select(
                kept_indices_all,
                torch.logical_and(
                    kept_indices_all >= start_index, kept_indices_all < end_index
                ),
            )
            kept_indices -= start_index
            start_index = end_index
            selected_feature_indices.append(kept_indices)
        return selected_feature_indices

    def _create_head_on_features(
        self,
        selected_indices: Tensor,
        layer_type: str,
        output_size: int,
        hidden_layer_size: Optional[int],
    ) -> nn.Module:
        in_feature_size = len(selected_indices)
        return super()._create_head_layers(
            layer_type, in_feature_size, output_size, hidden_layer_size
        )

    calls = 0

    def _create_feature_vec_resnet50(self, target_size: int):
        def add_to_feature_vec(
            module: nn.Module, input: torch.Tensor, output: torch.Tensor
        ) -> None:
            channels = output.shape[1]
            tgt_size = int(math.sqrt(target_size // channels))
            if tgt_size == 0:
                # use global pool if too many channels
                pooled_output = torch.mean(output, dim=(1, 2))
            else:
                pooled_output = nn.AdaptiveAvgPool2d(tgt_size).to(self.device)(output)
            pooled_output = torch.flatten(pooled_output, start_dim=1)
            # append its outputs to some tensor later serving as input for linear head
            self.feature_vec = torch.cat((self.feature_vec, pooled_output), dim=1)
            # TODO: remove below line, it's here for debug purposes
            self.calls += 1

        def add_to_feature_vec_2D(module, input, output) -> None:
            self.feature_vec = torch.cat((self.feature_vec, output), dim=1)
            # TODO: remove below line, it's here for debug purposes
            self.calls += 1

        first_relu = True
        # add features from layers according to appendix C
        for module in self.model.modules():
            if isinstance(module, nn.MaxPool2d):
                module.register_forward_hook(add_to_feature_vec)
            elif isinstance(module, nn.AdaptiveAvgPool2d):
                # INFO: in the paper, this is used. But if so, then it is added twice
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

    def _create_head_all_weights(self, output_size: int):
        # needed args - target_size

        # in resnet 50:
        #   sec 3.3, average pooling over non-overlapping patches, get target_size features per layer
        # in vit16b:
        if self.backbone_name == "resnet50":
            tgt_size = self.dataset_config.learning_params.resnet50.target_size
            self._create_feature_vec_resnet50(target_size=tgt_size)
            head = AllWeightHead(finetune_fs=self, output_size=output_size)
            self.model = nn.Sequential(self.model, head)
            with torch.inference_mode():
                self.model(torch.randn(size=(32, 3, 224, 224)))

        pass

    def _create_head_layers(
        self,
        layer_type: str,
        in_feature_size: int,
        output_size: int,
        hidden_layer_size: Optional[int] = None,
        *args,
        **kwargs,
    ) -> nn.Module:
        # ATM, this DOES NOT create a head on all weights, creates a regular linear head
        self._create_head_all_weights(output_size)

        # this should be working ATM, but it is just training a regular head!!!
        self._train_feature_selection()

        # compute relevance score for each feature, with current dict returns "random" in weird shape
        relevance_scores = self._compute_relevance_scores(self.fs_config)

        # select a given fraction of the features with highest relevance scores, might not work on 2D and up tensors of indices
        selected_indices = self._select_fraction(
            relevance_scores,
            self.fs_config.keep_fraction,
            self.fs_config.keep_fraction_offset,
            mean_interpolation_coef=self.fs_config.mean_interpolation_coef,
        )
        self.selected_indices = selected_indices

        # create and return new head which takes inputs from selected features
        head = self._create_head_on_features(
            selected_indices,
            layer_type,
            output_size,
            hidden_layer_size,
        )
        return head

    # def finetune_optimize(
    #     self,
    #     support_dataloader: DataLoader,
    #     dataset_config: ConfigDict,
    #     query_dataloader: DataLoader,
    # ) -> None:
    #     self.support_dataloader = support_dataloader
    #     self.dataset_config = dataset_config
    #     self.query_dataloader = query_dataloader

    #     self._setup_head(dataset_config)
