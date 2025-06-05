from importlib import import_module
from ml_collections import ConfigDict


def get_dataset_config(dataset_name: str, backbone: str) -> ConfigDict:
    """
    Fetches the config from a dataset and model name.

    Args:
         dataset_name (str): The name of the dataset.
         backbone (str): The name of the target model.

    Returns:
        Correctly crafted ConfigDict for training.

    Raises:
        NotImplementedError if there is no config for given dataset or backbone.
    """
    try:
        data_module = import_module(f"head2toe.configs_eval.datasets.{dataset_name}")
        config = getattr(data_module, "CONFIG")
        data_config = getattr(data_module, backbone)
    except AttributeError:
        raise NotImplementedError(
            f"No config for model named '{backbone}' found under ./config_eval/datasets/{dataset_name}.py"
        )

    config.learning_params.update(model_params=data_config)
    if not config.learning_params.log_freq:
        config.learning_params.update(log_freq=int(0.1 * data_config.training_steps))
    return config
