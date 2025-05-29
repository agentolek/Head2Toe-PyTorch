from configs_eval.config_utils import get_config
from configs_eval.models.resnet_linear import RESNET50LINEARCONFIG
from configs_eval.models.vitB16_linear import VIT16BLINEARCONFIG

from models.finetune import Finetune
from models.finetune_fs import FinetuneFS
from pipelines.new_input_pipeline import input_pipeline
from torchmetrics import Accuracy
import torch
import datetime

device = "cuda" if torch.cuda.is_available() else "cpu"


if __name__ == "__main__":
    model_config = RESNET50LINEARCONFIG
    # model_config = VIT16BLINEARCONFIG
    # just change this to Finetune/FinetuneFS to choose model
    model = Finetune(model_config)
    backbone = "resnet50"
    dataset = "cifar"

    data_config = get_config(dataset, backbone)

    train_dataloader, test_dataloader = input_pipeline(
        data_config=data_config,
        transform=model.preprocess,
    )

    model.finetune_optimize(
        dataset_config=data_config,
        support_dataloader=train_dataloader,
        query_dataloader=test_dataloader,
    )
    accuracy_fn = Accuracy("multiclass", num_classes=data_config.output_size).to(device)

    avg_loss, avg_acc = model.eval_model(test_dataloader, accuracy_fn=accuracy_fn)

    print(f"Loss on test: {avg_loss:.2f}\n Acc on test: {avg_acc:.2f}")
    logfile = f"{dataset}_{backbone}_{model.__class__.__qualname__}.txt"
    with open(logfile, "w") as f:
        f.write(f"Loss on test: {avg_loss:.2f}\n Acc on test: {avg_acc:.2f}\n\n")
