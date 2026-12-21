import torch
from torchvision.models import ResNet18_Weights, resnet18

model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
torch.save(model.state_dict(), "resnet/resnet18.pt")
print("saved resnet/resnet18.pt")
