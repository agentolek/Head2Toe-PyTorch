import copy
import torch
from sklearn import ensemble as skens
from sklearn import feature_selection as skfs
from models.finetune import Finetune


class FinetuneFS(Finetune):
    def _select_fraction(
        self, scores, keep_fraction, keep_fraction_offset, mean_interpolation_coef=0
    ):
        n_kept = keep_fraction_offset + int(torch.numel(scores) * keep_fraction)
        if mean_interpolation_coef > 0:
            scores, _ = self._interpolate_scores_towards_mean(
                scores, mean_interpolation_coef
            )
        _, sorted_indices = torch.topk(scores, k=n_kept)
        selected_indices = sorted_indices[keep_fraction_offset:]
        return selected_indices

    def _interpolate_scores_towards_mean(self, scores, coef):
        new_scores = []
        mean_scores = []
        for c_scores in torch.split(scores, self.embedding_sizes):
            c_score_mean = torch.mean(c_scores)
            mean_scores.append(c_score_mean)
            c_scores = c_scores * (1 - coef) + c_score_mean * coef
            new_scores.append(c_scores)
        return torch.cat(new_scores, 0), mean_scores

    def _broadcast_indices(self, kept_indices_all):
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

    def _calculate_scores(self, learning_config, dataset):
        config_fs = learning_config.feature_selection
        with torch.device("/CPU:0"):
            embeddings, labels = self._embed_dataset(dataset)
        if config_fs.type == "random":
            concat_embeddings = torch.cat(embeddings, -1)
            all_scores = torch.randn(concat_embeddings.shape[1:])
        elif config_fs.type.startswith("variance"):
            concat_embeddings = torch.cat(embeddings, -1)
            all_scores = torch.std(concat_embeddings, dim=0)
        elif config_fs.type.startswith("sklearn"):
            concat_embeddings = torch.cat(embeddings, -1)
            f_name = "_".join(config_fs.type.strip().split("_")[1:])
            if f_name == "trees":
                all_scores = (
                    skens.ExtraTreesClassifier(n_estimators=50)
                    .fit(concat_embeddings, labels)
                    .feature_importances_
                )
            else:
                score_fn = getattr(skfs, f_name)
                all_scores = (
                    skfs.SelectPercentile(score_fn)
                    .fit(concat_embeddings, labels)
                    .scores_
                )
        elif config_fs.type.startswith("connectivity"):
            new_config = copy.deepcopy(learning_config)
            new_config.feature_selection.type = "none"
            if new_config.feature_selection.is_overwrite:
                overwrite_dict = new_config.feature_selection.learning_config_overwrite
                for k, v in overwrite_dict.items():
                    setattr(new_config, k, v)
            output_head = self._optimize_finetune(
                new_config, dataset, None, return_output_head=True
            )
            weights = output_head.layers[0].kernel

            if config_fs.type == "connectivity_l1":
                all_scores = torch.sum(torch.abs(weights), dim=1)
            elif config_fs.type == "connectivity_l2layer":
                if learning_config.group_lrp_is_embedding:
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
            elif config_fs.type == "connectivity_l2":
                all_scores = torch.sum(weights**2, dim=1)
            elif config_fs.type == "connectivity_linf":
                all_scores, _ = torch.max(torch.abs(weights), dim=1)
            else:
                raise ValueError(f"config_fs.type: {config_fs.type} not valid")
            del output_head, weights
        else:
            raise ValueError(f"{config_fs.type} is not valid")
        return all_scores

    def _select_features(self, dataset, learning_config):
        config_fs = learning_config.feature_selection
        if config_fs.type == "none":
            return None, None
        if config_fs.average_over_k > 1:
            all_scores = []
            for _ in range(config_fs.average_over_k):
                all_scores.append(self._calculate_scores(learning_config, dataset))
            all_scores = torch.mean(torch.stack(all_scores), 0)
        else:
            all_scores = self._calculate_scores(learning_config, dataset)
        kept_indices_all = self._select_fraction(
            all_scores,
            config_fs.keep_fraction,
            config_fs.keep_fraction_offset,
            mean_interpolation_coef=config_fs.mean_interpolation_coef,
        )
        _, mean_scores = self._interpolate_scores_towards_mean(all_scores, 1.0)
        selected_feature_indices = self._broadcast_indices(kept_indices_all)
        return selected_feature_indices, mean_scores

    def evaluate(
        self, learning_config, support_dataset, query_dataset, fs_dataset=None
    ):
        if fs_dataset:
            selected_feature_indices, mean_scores = self._select_features(
                fs_dataset, learning_config
            )
        else:
            selected_feature_indices, mean_scores = self._select_features(
                support_dataset, learning_config
            )
        metrics = self._optimize_finetune(
            learning_config,
            support_dataset,
            query_dataset,
            selected_feature_indices=selected_feature_indices,
        )
        return_dict = self._process_metrics(metrics)

        if selected_feature_indices is not None:
            for backbone_name, sfi, mean_score in zip(
                self.backbone_names, selected_feature_indices, mean_scores
            ):
                return_dict[f"fs_count_{backbone_name}/"] = torch.numel(sfi)
                return_dict[f"fs_meanscore_{backbone_name}/"] = mean_score.numpy()
                return_dict[f"pickle_sfi_{backbone_name}"] = sfi.numpy()
        return return_dict

    def _create_head_layers(
        self,
        layer_type: str,
        in_feature_size: int,
        output_size: int,
        hidden_layer_size: int = None,
        *args,
        **kwargs,
    ):
        """
        Creates a custom head which takes its inputs from selected parameters from
        all over the model, using the Feature Selection method.
        """
        return super()._create_head_layers(
            layer_type, in_feature_size, output_size, hidden_layer_size, *args, **kwargs
        )


def run_finetune_fs():
    model = FinetuneFS(finetune_models.modelconfig)
    train_dataloader, test_dataloader = finetune_models.get_test_data(
        "/home/marta_piraszewska/sem_4/zprp/zprp_25l/datasets/"
    )
    model.finetune_optimize(
        dataset_config=finetune_models.caltechconfig,
        support_dataloader=train_dataloader,
        query_dataloader=test_dataloader,
    )
    model.eval_model(test_dataloader)


if __name__ == "__main__":
    run_finetune_fs()
