from torchvision.io import decode_image
from torchvision.models import resnet50, ResNet50_Weights, vit_b_16, ViT_B_16_Weights
import torch
import torchinfo
import torchvision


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
    )


# img = decode_image("head2toe/models/assets/cat.jpg")

# weights = ViT_B_16_Weights.DEFAULT
# model = vit_b_16(weights=weights)
weights = ResNet50_Weights.DEFAULT
model = resnet50(weights=weights)
model.eval()

model.relu = torch.nn.ReLU()
# torch.save(model.state_dict())
display_params_fancy(model, 224)

preprocess = weights.transforms()

# batch = preprocess(img).unsqueeze(0)

# prediction = model(batch).squeeze(0).softmax(0)
# class_id = prediction.argmax().item()
# score = prediction[class_id].item()
# category_name = weights.meta["categories"][class_id]
# print(f"{category_name}: {100 * score:.1f}%")
