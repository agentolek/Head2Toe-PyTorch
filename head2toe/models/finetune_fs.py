from models.finetune import Finetune


class FinetuneFS(Finetune):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)

    def _create_head_all_weights(self):
        pass

    def _train_feature_selection(self):
        pass

    def _compute_relveance_scores(self):
        pass

    def _select_fraction(self):
        pass

    def _create_head_on_features(self):
        pass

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
        # create a new head which uses all the layers

        # train model with LRP regularization

        # compute relevance score for each feature

        # select a given fraction of the features with highest relevance scores

        # create and return new head which takes inputs from selected features
