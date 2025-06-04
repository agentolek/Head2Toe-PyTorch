from importlib import import_module


def get_config(dataset_name, model_name):
    try:
        data_module = import_module(f"head2toe.configs_eval.datasets.{dataset_name}")
        config = getattr(data_module, "CONFIG")
        data_config = getattr(data_module, model_name)
    except AttributeError:
        raise NotImplementedError(
            f"No config for model named '{model_name}' found under ./config_eval/datasets/{dataset_name}.py"
        )

    config.learning_params.update(model_params=data_config)
    if not config.learning_params.log_freq:
        config.learning_params.update(log_freq=int(0.1 * data_config.training_steps))
    return config
