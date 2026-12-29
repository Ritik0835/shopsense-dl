from pathlib import Path

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, UploadFile
from base.image_input import read_image
from torchvision.models import ResNet18_Weights, resnet18

HERE = Path(__file__).parent
weights = ResNet18_Weights.IMAGENET1K_V1
CATEGORIES = weights.meta["categories"]
preprocess = weights.transforms()

model = resnet18()
model.load_state_dict(torch.load(HERE / "resnet18.pt", map_location="cpu"))
model.eval()

app = FastAPI(title="ShopSense ResNet18 service")


@app.get("/health")
def health():
    return {"status": "ok", "service": "resnet"}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    img = read_image(file)
    x = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0]
    top = probs.topk(5)
    return {"results": [
        {"label": CATEGORIES[i], "confidence": round(float(p), 4)}
        for p, i in zip(top.values, top.indices)
    ]}
