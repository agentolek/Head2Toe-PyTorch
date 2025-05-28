from data_config import DEFAULTCONFIG
from importlib import import_module

def get_config(dataset_name, model_name):
    config = DEFAULTCONFIG
    config.update(dataset_name=dataset_name)
    data_module = import_module(f'datasets.{dataset_name}')

    try:
        data_config = getattr(data_module, model_name)
    except AttributeError:
        raise ValueError(f"No config for model named '{model_name}' found in ./config_eval/datasets/{dataset_name}.py")

    config.learning_params.update(model_params=data_config)
    return config