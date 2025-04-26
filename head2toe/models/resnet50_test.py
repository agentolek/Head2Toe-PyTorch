from torchvision.io import decode_image
from torchvision.models import resnet50, ResNet50_Weights
import torch
import torchinfo

img = decode_image("head2toe/models/assets/cat.jpg")

weights = ResNet50_Weights.DEFAULT
model = resnet50(weights=weights)
model.eval()

torch.save(model.state_dict())

preprocess = weights.transforms()

batch = preprocess(img).unsqueeze(0)

prediction = model(batch).squeeze(0).softmax(0)
class_id = prediction.argmax().item()
score = prediction[class_id].item()
category_name = weights.meta["categories"][class_id]
print(f"{category_name}: {100 * score:.1f}%")
