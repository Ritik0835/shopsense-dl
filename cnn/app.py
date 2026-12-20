import io
from pathlib import Path

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from model import CLASSES, SimpleCNN
from PIL import Image
from torchvision import transforms

HERE = Path(__file__).parent

model = SimpleCNN()
model.load_state_dict(torch.load(HERE / "cnn.pt", map_location="cpu"))
model.eval()

tfm = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),
])

app = FastAPI(title="ShopSense CNN service")


@app.get("/health")
def health():
    return {"status": "ok", "service": "cnn"}


@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("L")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the image file")
    x = tfm(img).unsqueeze(0)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0]
    top = int(probs.argmax())
    return {"label": CLASSES[top], "confidence": round(float(probs[top]), 4)}
