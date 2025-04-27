from head2toe.models.finetune import Finetune
import pytest
import torch


def test_forward_resnet(dummy_resnet_model_linear: Finetune):
    values = torch.rand(size=(10, 3, 240, 240)).to(dummy_resnet_model_linear.device)
    dummy_resnet_model_linear(values)


def test_forward_vitB16(dummy_vitB16_model_linear: Finetune):
    values = torch.rand(size=(10, 3, 224, 224)).to(dummy_vitB16_model_linear.device)
    dummy_vitB16_model_linear(values)
