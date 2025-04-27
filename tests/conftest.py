import pytest
from ml_collections import ConfigDict
from head2toe.models.finetune import Finetune


@pytest.fixture
def dummy_model_config():
    return ConfigDict(
        {"device": "cpu", "backbone": ConfigDict({"name": "resnet50", "frozen": True})}
    )


@pytest.fixture
def dummy_resnet_model_linear(dummy_model_config):
    return Finetune(dummy_model_config)


@pytest.fixture
def dummy_vitB16_model_linear(dummy_model_config):
    dummy_model_config.backbone.name = "vitB16"
    return Finetune(dummy_model_config)
