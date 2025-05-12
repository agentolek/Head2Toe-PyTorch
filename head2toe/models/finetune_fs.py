from models.finetune import Finetune
from ml_collections import ConfigDict
from sklearn import ensemble as skens
from sklearn import feature_selection as skfs
import torch


def get_fs_config():
    learning_config = ConfigDict({
        'feature_selection':
            ConfigDict({
                # Following types exist: 'connectivity_mask',
                # 'connectivity_l1', 'random', 'none', 'variance' and
                # 'sklearn_x' where x in
                # [chi2, f_classif, mutual_info_classif, trees]
                'type': 'none',
                'fs_dataset': '',
                'is_overwrite': False,
                'average_over_k': 1,
                'keep_fraction': 0.1,
                'keep_fraction_offset': 0,
                'mean_interpolation_coef': 0.,
                # 'learning_config_overwrite':
                #     ConfigDict({
                #         'group_lrp_regularizer_coef': 1e-4,
                #         'finetune_backbones': False,
                #     })
            }),
    })
    return learning_config


class FinetuneFS(Finetune):
    def __init__(self, config, fs_config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.embedding_sizes = self._get_embedding_sizes()
        self.fs_config = fs_config

    def _get_embedding_sizes(self):
        if self.backbone_name == "resnet50":
            return [2048]
        elif self.backbone_name == "vitB16":
            return [768]
        else:
            raise NotImplementedError(
                f"Backbone {self.backbone_name} not supported!")

    def _create_head_all_weights(self, layer_type, in_feature_size,
                                 output_size, hidden_layer_size):
        head_all_weights = self._create_head_layers(
            layer_type=layer_type,
            in_feature_size=in_feature_size,
            output_size=output_size,
            hidden_layer_size=hidden_layer_size,
        )
        return head_all_weights

    def _train_feature_selection():
        # TODO
        pass

    def _embed_batch(self, x, is_training=False):
        embedding_list = []
        for backbone in self.backbones:
            output_backbone = backbone(x, training=is_training)
            if isinstance(output_backbone, list):
                for out in output_backbone:
                    embedding_list.append(out)
            else:
                embedding_list.append(output_backbone)
        return embedding_list

    def _embed_dataset(self, dataset):
        batch_embedding_lists = []
        labels = []
        for x, y in dataset:
            labels.append(y)
            batch_embedding_lists.append(self._embed_batch(x))

        labels = torch.concat(labels, axis=0)
        output_embeddings = []
        for i in range(len(batch_embedding_lists[0])):
            embedding_i = [batch[i] for batch in batch_embedding_lists]
            output_embeddings.append(torch.concat(embedding_i, axis=0))
        return output_embeddings, labels

    def _compute_relveance_scores(self, learning_config, dataset):
        config_fs = learning_config.feature_selection
        embeddings, labels = self._embed_dataset(dataset)
        if config_fs.type == "random":
            all_scores = torch.randn(embeddings.shape[1])

        elif config_fs.type.startswith("variance"):
            all_scores = torch.std(embeddings, dim=0)

        elif config_fs.type.startswith("sklearn"):
            embeddings_np = embeddings.cpu().numpy()
            labels_np = labels.cpu().numpy()
            f_name = "_".join(config_fs.type.strip().split("_")[1:])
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
            raise ValueError(f"Unknown FS type: {config_fs.type}")

        return all_scores

    def _select_fraction(self, scores, keep_fraction, keep_fraction_offset,
                         mean_interpolation_coef=0):
        n_kept = keep_fraction_offset + int(
            torch.numel(scores) * keep_fraction)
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
                    kept_indices_all >= start_index,
                    kept_indices_all < end_index
                ),
            )
            kept_indices -= start_index
            start_index = end_index
            selected_feature_indices.append(kept_indices)
        return selected_feature_indices

    def _create_head_on_features(self, selected_indices, layer_type,
                                 output_size, hidden_layer_size):
        in_feature_size = len(selected_indices)
        return self._create_head_layers(
            layer_type=layer_type,
            in_feature_size=in_feature_size,
            output_size=output_size,
            hidden_layer_size=hidden_layer_size
        )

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
        Creates a custom head which takes its inputs from selected parameters
        from all over the model, using the Feature Selection method.
        """
        # create a new head which uses all the layers
        head_all_weights = self._create_head_all_weights(
            layer_type, in_feature_size, output_size, hidden_layer_size
        )

        # train model with LRP regularization
        self._train_feature_selection(head_all_weights)

        # compute relevance score for each feature
        relevance_scores = self._compute_relveance_scores()

        # select a given fraction of the features with highest relevance scores
        selected_indices = self._select_fraction(
            relevance_scores,
            self.fs_config.keep_fraction,
            self.fs_config.keep_fraction_offset,
            mean_interpolation_coef=self.fs_config.mean_interpolation_coef
        )

        # create and return new head which takes inputs from selected features
        head = self._create_head_on_features(
            selected_indices, layer_type, output_size, hidden_layer_size
        )
        return head
