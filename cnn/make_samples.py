from pathlib import Path

from model import CLASSES
from torchvision import datasets

out = Path("cnn/samples")
out.mkdir(exist_ok=True)
ds = datasets.FashionMNIST("data", train=False, download=True)
for i in range(5):
    img, label = ds[i]
    name = CLASSES[label].replace("/", "-").replace(" ", "_")
    img.save(out / f"sample_{i}_{name}.png")
print("saved 5 samples to cnn/samples")
