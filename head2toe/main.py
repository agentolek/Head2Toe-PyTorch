from configs_eval.datasets.flowers102 import FLOWERS102CONFIG
from configs_eval.models.resnet_linear import RESNET50LINEARCONFIG
from configs_eval.models.vitB16_linear import VIT16BLINEARCONFIG

from models.finetune import Finetune
from models.finetune_fs import FinetuneFS
from pipelines.input_pipeline import input_pipeline
from torchmetrics import Accuracy
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

# def get_test_data(path):
#     weights = torchvision.models.ResNet50_Weights.DEFAULT

#     data = torchvision.datasets.Flowers102(
#         root=path, download=True, transform=weights.transforms()
#     )
#     train_data, test_data = torch.utils.data.random_split(data, [0.8, 0.2])
#     # test_data = torchvision.datasets.Flowers102(
#     #     root=path, download=True, train=False, transform=weights.transforms()
#     # )
#     train_dataloader = torch.utils.data.DataLoader(
#         train_data, batch_size=32, shuffle=True
#     )
#     test_dataloader = torch.utils.data.DataLoader(
#         test_data, batch_size=50, shuffle=True
#     )
#     print(len(train_data), len(test_data))
#     return train_dataloader, test_dataloader


if __name__ == "__main__":
    model_config = RESNET50LINEARCONFIG
    # model_config = VIT16BLINEARCONFIG
    # just change this to "Finetune" in order to run the base model
    model = FinetuneFS(model_config)
    # train_dataloader, test_dataloader = get_test_data(
    #     "/home/agentolek/ZPRP/zprp_25l/datasets/"
    # )
    train_dataloader, test_dataloader = input_pipeline(
        data_config=FLOWERS102CONFIG,
        transform=model.preprocess,
    )

    model.finetune_optimize(
        dataset_config=FLOWERS102CONFIG,
        support_dataloader=train_dataloader,
        query_dataloader=test_dataloader,
    )
    accuracy_fn = Accuracy("multiclass", num_classes=FLOWERS102CONFIG.output_size).to(
        device
    )

    avg_loss, avg_acc = model.eval_model(test_dataloader, accuracy_fn=accuracy_fn)
    print(f"Loss on test: {avg_loss:.2f}, Acc on test: {avg_acc:.2f}")
