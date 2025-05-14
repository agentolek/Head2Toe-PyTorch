from finetune import Finetune
from ml_collections import ConfigDict
from sklearn import ensemble as skens
from sklearn import feature_selection as skfs
import torch
from torchmetrics import Accuracy
from tqdm.auto import tqdm
import torch.nn as nn
import torchvision
from typing import List, Optional, Tuple, Union
from torch import Tensor
from torch.utils.data import DataLoader

from configs_eval.datasets.flowers102 import FLOWERS102CONFIG
from configs_eval.models.resnet_linear import RESNET50LINEARCONFIG


def get_fs_config():
    fs_config = ConfigDict({
        'feature_selection':
            ConfigDict({
                # Following types exist: 'connectivity_mask',
                # 'connectivity_l1', 'random', 'none', 'variance' and
                # 'sklearn_x' where x in
                # [chi2, f_classif, mutual_info_classif, trees]
                'type': 'random',
                'fs_dataset': '',
                'is_overwrite': False,
                'average_over_k': 1,
                'keep_fraction': 0.1,
                'keep_fraction_offset': 0,
                'mean_interpolation_coef': 0.,
                'group_lrp_regularizer_coef':  1e-4,
                'group_lrp_regularizer_r': 2.,
                'group_lrp_regularizer_p': 1.,
                # 'learning_config_overwrite':
                #     ConfigDict({
                #         'group_lrp_regularizer_coef': 1e-4,
                #         'finetune_backbones': False,
                #     })
            }),
    })
    return fs_config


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
        self.r = float(r) if r != 'inf' else float('inf')
        self.p = float(p) if p != 'inf' else float('inf')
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


class FinetuneFS(Finetune):
    def __init__(self, config: ConfigDict, *args, **kwargs) -> None:
        super().__init__(config, *args, **kwargs)
        self.embedding_sizes: List[int] = self._get_embedding_sizes()
        self.fs_config: ConfigDict = config.feature_selection

    def _get_embedding_sizes(self) -> List[int]:
        if self.backbone_name == "resnet50":
            return [2048]
        elif self.backbone_name == "vitB16":
            return [768]
        else:
            raise NotImplementedError(
                f"Backbone {self.backbone_name} not supported!")

    def _create_head_all_weights(
        self,
        layer_type: str,
        in_feature_size: int,
        output_size: int,
        hidden_layer_size: Optional[int],
    ):
        head_all_weights = super()._create_head_layers(
            layer_type, in_feature_size, output_size, hidden_layer_size
        )
        self.model.head = head_all_weights
        self.model.to(self.device)

    def _train_feature_selection(self) -> None:
        name = self.backbone_name
        learning_config = getattr(self.dataset_config.learning_params, name)
        optimizer = self._setup_optimizer(learning_config)

        if learning_config.use_cosine_decay:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=learning_config.training_steps)
        else:
            scheduler = None

        accuracy_fn = Accuracy("multiclass",
                               num_classes=self.dataset_config.output_size)

        self.group_lrp = GroupLRP(
            coef=self.fs_config.group_lrp_regularizer_coef,
            r=self.fs_config.group_lrp_regularizer_r,
            p=self.fs_config.group_lrp_regularizer_p,
            group_sizes=self.embedding_sizes
        )

        def regularization_fn() -> Tensor:
            l1_l2 = self._calc_regularization(learning_config.l1_regularizer,
                                              learning_config.l2_regularizer)
            head_weights = None
            for module in self.model.head.modules():
                if isinstance(module, nn.Linear):
                    head_weights = module.weight
                    break
            if head_weights is None:
                raise ValueError(
                    "No Linear layer with weights found in model head."
                    )
            lrp_penalty = self.group_lrp(head_weights)
            return l1_l2 + lrp_penalty

        step_count = 0
        pbar = tqdm(total=learning_config.training_steps + 1)
        while step_count < learning_config.training_steps:
            running_loss, running_acc = 0, 0
            for _, data in enumerate(self.support_dataloader):
                self.train()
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

            avg_loss = running_loss / len(self.support_dataloader.dataset)
            avg_acc = running_acc / len(self.support_dataloader.dataset)
            print(
                f"Steps taken: {step_count} Avg loss: "
                f"{avg_loss:.2f} Avg acc: {avg_acc:.2f}"
            )

        pbar.close()

    def _embed_batch(
            self, x: Tensor, is_training: bool = False) -> List[Tensor]:
        output_backbone = self.model(x)
        if isinstance(output_backbone, list):
            return output_backbone
        else:
            return [output_backbone]

    def _embed_dataset(
            self, dataset: DataLoader) -> Tuple[List[Tensor], Tensor]:
        batch_embedding_lists: List[List[Tensor]] = []
        labels: List[Tensor] = []
        for x, y in dataset:
            labels.append(y)
            batch_embedding_lists.append(self._embed_batch(x))

        labels = torch.concat(labels, axis=0)
        output_embeddings = []
        for i in range(len(batch_embedding_lists[0])):
            embedding_i = [batch[i] for batch in batch_embedding_lists]
            output_embeddings.append(torch.concat(embedding_i, axis=0))
        return output_embeddings, labels

    def _compute_relevance_scores(self, learning_config: ConfigDict) -> Tensor:
        embeddings, labels = self._embed_dataset(self.support_dataloader)
        embeddings = torch.cat(embeddings, dim=-1)
        if learning_config.type == "random":
            all_scores = torch.randn(embeddings.shape[1])

        elif learning_config.type.startswith("variance"):
            all_scores = torch.std(embeddings, dim=0)

        elif learning_config.type.startswith("sklearn"):
            embeddings_np = embeddings.cpu().numpy()
            labels_np = labels.cpu().numpy()
            f_name = "_".join(learning_config.type.strip().split("_")[1:])
            if f_name == "trees":
                clf = skens.ExtraTreesClassifier(n_estimators=50)
                clf.fit(embeddings_np, labels_np)
                all_scores = torch.tensor(clf.feature_importances_)
            else:
                score_fn = getattr(skfs, f_name)
                selector = skfs.SelectPercentile(score_fn)
                selector.fit(embeddings_np, labels_np)
                all_scores = torch.tensor(selector.scores_)
        else:
            raise ValueError(f"Unknown FS type: {learning_config.type}")
        return all_scores

    def _select_fraction(
        self,
        scores: Tensor,
        keep_fraction: float,
        keep_fraction_offset: int,
        mean_interpolation_coef: float = 0
    ) -> Tensor:
        n_kept = keep_fraction_offset + int(
            torch.numel(scores) * keep_fraction
        )
        if mean_interpolation_coef > 0:
            scores, _ = self._interpolate_scores_towards_mean(
                scores, mean_interpolation_coef
            )
        _, sorted_indices = torch.topk(scores, k=n_kept)
        return sorted_indices[keep_fraction_offset:]

    def _interpolate_scores_towards_mean(
            self, scores: Tensor, coef: float
            ) -> Tuple[Tensor, List[Tensor]]:
        new_scores = []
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
                    kept_indices_all >= start_index,
                    kept_indices_all < end_index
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
        hidden_layer_size: Optional[int]
    ) -> nn.Module:
        in_feature_size = len(selected_indices)
        return super()._create_head_layers(
            layer_type, in_feature_size, output_size, hidden_layer_size
        )

    def _create_head_layers(
        self,
        layer_type: str,
        in_feature_size: int,
        output_size: int,
        hidden_layer_size: Optional[int] = None,
        *args,
        **kwargs
    ) -> nn.Module:
        self._create_head_all_weights(layer_type, in_feature_size, output_size,
                                      hidden_layer_size)
        self._train_feature_selection()

        # compute relevance score for each feature
        relevance_scores = self._compute_relevance_scores(self.fs_config)

        # select a given fraction of the features with highest relevance scores
        selected_indices = self._select_fraction(
            relevance_scores,
            self.fs_config.keep_fraction,
            self.fs_config.keep_fraction_offset,
            mean_interpolation_coef=self.fs_config.mean_interpolation_coef
        )

        # create and return new head which takes inputs from selected features
        head = self._create_head_on_features(
            selected_indices, layer_type, output_size, hidden_layer_size,
        )
        return head

    def finetune_optimize(
        self,
        support_dataloader: DataLoader,
        dataset_config: ConfigDict,
        query_dataloader: DataLoader
    ) -> None:
        self.support_dataloader = support_dataloader
        self.dataset_config = dataset_config
        self.query_dataloader = query_dataloader

        self._setup_head(dataset_config)


def get_test_data(path: str) -> Tuple[DataLoader, DataLoader]:
    weights = torchvision.models.ResNet50_Weights.DEFAULT

    data = torchvision.datasets.Flowers102(
        root=path, download=True, transform=weights.transforms()
    )
    train_data, test_data = torch.utils.data.random_split(data, [0.8, 0.2])
    train_dataloader = torch.utils.data.DataLoader(
        train_data, batch_size=32, shuffle=True
    )
    test_dataloader = torch.utils.data.DataLoader(
        test_data, batch_size=50, shuffle=True
    )
    return train_dataloader, test_dataloader


if __name__ == "__main__":
    model = Finetune(RESNET50LINEARCONFIG)
    train_dataloader, test_dataloader = get_test_data(
        "/home/marta_piraszewska/sem_4/zprp/zprp_25l/datasets/"
    )
    model.finetune_optimize(
        dataset_config=FLOWERS102CONFIG,
        support_dataloader=train_dataloader,
        query_dataloader=test_dataloader,
    )
    # model.eval_model(test_dataloader)
