from head2toe.configs.config_utils import get_dataset_config
from head2toe.configs.models.resnet_linear import RESNET50CONFIG
from head2toe.configs.models.vitB16_linear import VIT16BCONFIG

from head2toe.models.finetune import Finetune
from head2toe.models.finetune_fs import FinetuneFS
from head2toe.input_pipeline import input_pipeline
import argparse
import sys
from torch.utils.tensorboard.writer import SummaryWriter


ALLOWED_DATASETS = [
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
        choices=ALLOWED_DATASETS,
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
        model_config = RESNET50CONFIG
    else:
        model_config = VIT16BCONFIG

    data_config = get_dataset_config(args.dataset, args.backbone)

    log_fn = f"{args.dataset}_{args.backbone}_{args.model.lower()}"
    writer = SummaryWriter("runs/" + log_fn)

    if args.model == "Finetune":
        model = Finetune(model_config, data_config)
    else:
        model = FinetuneFS(model_config, data_config)

    train_dataloader, test_dataloader = input_pipeline(
        data_config=data_config,
        transform=model.preprocess,
    )

    model.finetune_optimize(
        support_dataloader=train_dataloader,
        query_dataloader=test_dataloader,
    )

    print("Running final eval...")
    avg_loss, avg_acc = model.eval_model(test_dataloader)
    print(f"Loss on test: {avg_loss:.2f} Acc on test: {avg_acc:.2f}")
    with open("results.txt", "a") as f:
        f.write(log_fn + "\n")
        f.write(f"Loss on test: {avg_loss:.2f} Acc on test: {avg_acc:.2f}\n")
