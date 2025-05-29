from head2toe.configs_eval.config_utils import get_config
from head2toe.configs_eval.models.resnet_linear import RESNET50LINEARCONFIG
from head2toe.configs_eval.models.vitB16_linear import VIT16BLINEARCONFIG

from head2toe.models.finetune import Finetune
from head2toe.models.finetune_fs import FinetuneFS
from head2toe.pipelines.new_input_pipeline import input_pipeline
from torchmetrics import Accuracy
import torch
import argparse

device = "cuda" if torch.cuda.is_available() else "cpu"

datasets = ["cifar", "svhn", "caltech101", "dtd", "oxford_flowers102", "oxford_iiit_pet", "sun397", "resisc45",
    "eurosat", "patch_camelyon", "diabetic_retinopathy", "clevr_count", "clevr_dist", "dsprites_loc",
    "dsprites_ori", "smallnorb_azi", "smallnorb_ele", "dmlab", "kitti"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a model with specified configuration.")

    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset name")
    parser.add_argument("--backbone", type=str, required=True,
                        help="Model backbone (resnet50, vitB16)")
    parser.add_argument("--model", type=str, required=True,
                        help="Model name or configuration variant")
    args = parser.parse_args()

    if args.backbone == "resnet50":
        model_config = RESNET50LINEARCONFIG
    elif args.backbone == "vitB16":
        model_config = VIT16BLINEARCONFIG
    else:
        raise ValueError(f"Backbone {args.backbone} not supported")

    # just change this to Finetune/FinetuneFS to choose model
    if args.model == "Finetune":
        model = Finetune(model_config)
    elif args.model == "FinetuneFS":
        model = FinetuneFS(model_config)
    else:
        raise ValueError(f"Model {args.model} not supported")

    if args.dataset not in datasets:
        raise ValueError(f"Dataset {args.dataset} not supported")

    backbone = args.backbone
    dataset = args.dataset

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
    with open(logfile, "a") as f:
        f.write(f"Loss on test: {avg_loss:.2f}\n Acc on test: {avg_acc:.2f}\n\n")
