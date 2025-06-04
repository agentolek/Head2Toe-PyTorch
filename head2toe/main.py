from head2toe.configs_eval.config_utils import get_config
from head2toe.configs_eval.models.resnet_linear import RESNET50LINEARCONFIG
from head2toe.configs_eval.models.vitB16_linear import VIT16BLINEARCONFIG

from head2toe.models.finetune import Finetune
from head2toe.models.finetune_fs import FinetuneFS
from head2toe.pipelines.new_input_pipeline import input_pipeline
from torchmetrics import Accuracy
import torch
import argparse
import sys
from torch.utils.tensorboard.writer import SummaryWriter


device = "cuda" if torch.cuda.is_available() else "cpu"

allowed_datasets = [
    "cifar",
    "svhn",
    "caltech101",
    "dtd",
    "oxford_flowers102",
    "oxford_iiit_pet",
    "sun397",
    "resisc45",
    "eurosat",
    "patch_camelyon",
    "diabetic_retinopathy",
    "clevr_count",
    "clevr_dist",
    "dsprites_loc",
    "dsprites_ori",
    "smallnorb_azi",
    "smallnorb_ele",
    "dmlab",
    "kitti",
]


def parse_args(args):
    parser = argparse.ArgumentParser(
        description="Train a model with specified configuration."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=allowed_datasets,
        help="Dataset name",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        required=True,
        choices=["resnet50", "vitB16"],
        help="Model backbone (resnet50, vitB16)",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["Finetune", "FinetuneFS"],
        help="Model name or configuration variant",
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args(sys.argv)

    if args.backbone == "resnet50":
        model_config = RESNET50LINEARCONFIG
    else:
        model_config = VIT16BLINEARCONFIG

    if args.model == "Finetune":
        model = Finetune(model_config)
    else:
        model = FinetuneFS(model_config)

    data_config = get_config(args.dataset, args.backbone)

    train_dataloader, test_dataloader = input_pipeline(
        data_config=data_config,
        transform=model.preprocess,
    )

    log_fn = f"{args.dataset}_{args.backbone}_{model.__class__.__qualname__.lower()}"
    writer = SummaryWriter("runs/" + log_fn)

    model.finetune_optimize(
        dataset_config=data_config,
        support_dataloader=train_dataloader,
        query_dataloader=test_dataloader,
        writer=writer,
    )
    accuracy_fn = Accuracy("multiclass", num_classes=data_config.output_size).to(device)

    print(f"running final eval...")
    avg_loss, avg_acc = model.eval_model(test_dataloader, accuracy_fn=accuracy_fn)
    print(f"Loss on test: {avg_loss:.2f} Acc on test: {avg_acc:.2f}")
    with open("results.txt", "a") as f:
        f.write(log_fn + '\n')
        f.write(f"Loss on test: {avg_loss:.2f} Acc on test: {avg_acc:.2f}\n")
