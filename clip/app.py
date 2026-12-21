import io
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

HERE = Path(__file__).parent
model = CLIPModel.from_pretrained(HERE / "model")
processor = CLIPProcessor.from_pretrained(HERE / "model")
model.eval()

DEFAULT_LABELS = [
    "airplane", "car", "bus", "bicycle", "motorcycle", "truck", "boat",
    "chair", "plastic chair", "sofa", "table", "bed", "lamp", "desk",
    "laptop", "phone", "keyboard", "television", "headphones", "camera", "watch",
    "backpack", "handbag", "shoe", "sneaker", "t-shirt", "dress", "jacket", "hat",
    "bottle", "cup", "plate", "book", "clock", "plant",
    "dog", "cat", "bird", "horse", "person",
]

app = FastAPI(title="ShopSense CLIP service")


@app.get("/health")
def health():
    return {"status": "ok", "service": "clip"}


@app.post("/classify")
async def classify(file: UploadFile = File(...), labels: str = Form("")):
    names = [x.strip() for x in labels.split(",") if x.strip()] or DEFAULT_LABELS
    names = list(dict.fromkeys(names))
    if len(names) < 2:
        raise HTTPException(status_code=400, detail="Give at least 2 labels")
    if len(names) > 50:
        raise HTTPException(status_code=400, detail="Use at most 50 labels")
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the image file")

    prompts = [f"a photo of a {n}" for n in names]
    inputs = processor(text=prompts, images=img, return_tensors="pt", padding=True)
    with torch.no_grad():
        probs = model(**inputs).logits_per_image.softmax(dim=1)[0]
    top = probs.topk(min(5, len(names)))
    return {"results": [
        {"label": names[i], "confidence": round(float(p), 4)}
        for p, i in zip(top.values, top.indices)
    ]}
