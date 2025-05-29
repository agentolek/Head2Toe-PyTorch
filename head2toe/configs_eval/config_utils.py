from head2toe.configs_eval.data_config import DEFAULTCONFIG
from importlib import import_module


def get_config(dataset_name, model_name):
    config = DEFAULTCONFIG
    config.update(dataset_name=dataset_name)

    try:
        data_module = import_module(f"head2toe.configs_eval.datasets.{dataset_name}")
        data_config = getattr(data_module, model_name)
        config.update(output_size=getattr(data_module, "output_size"))
    except AttributeError:
        raise NotImplementedError(
            f"No config for model named '{model_name}' found under ./config_eval/datasets/{dataset_name}.py"
        )

    config.learning_params.update(model_params=data_config)
    return config
