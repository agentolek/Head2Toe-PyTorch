from torchvision.io import decode_image
from torchvision.models import resnet50, ResNet50_Weights, vit_b_16, ViT_B_16_Weights
import torch
import torchinfo
import torchvision
from torchviz import make_dot


def display_params_fancy(model, input_size):
    torchinfo.summary(
        model,
        input_size=(
            1,
            3,
            input_size,
            input_size,
        ),
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"],
        depth=5,
    )


def create_computation_graph_resnet50(model, filename):
    preprocess = ResNet50_Weights.DEFAULT.transforms()
    img = decode_image("/home/agentolek/ZPRP/zprp_25l/head2toe/models/assets/cat.jpeg")
    batch = preprocess(img).unsqueeze(0)

    make_dot(
        model(batch),
        params=dict(model.named_parameters()),
        show_attrs=True,
        show_saved=True,
    ).render(filename=filename, directory="/home/agentolek/ZPRP/zprp_25l/debug")


if __name__ == "__main__":
    weights = ViT_B_16_Weights.DEFAULT
    model = vit_b_16(weights=weights)
    # weights = ResNet50_Weights.DEFAULT
    # model = resnet50(weights=weights)
    model.eval()

    # torch.save(model.state_dict())
    # display_params_fancy(model, 224)

    preprocess = weights.transforms()

    # for name, module in model.named_modules():
    #     if isinstance(module, torch.nn.LayerNorm):
    #         print(name)

    # prediction = model(batch).squeeze(0).softmax(0)
    # class_id = prediction.argmax().item()
    # score = prediction[class_id].item()
    # category_name = weights.meta["categories"][class_id]
    # print(f"{category_name}: {100 * score:.1f}%")
