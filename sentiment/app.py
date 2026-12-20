from pathlib import Path

import torch
import torch.nn.functional as F
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).parent
tok = AutoTokenizer.from_pretrained(HERE / "model")
model = AutoModelForSequenceClassification.from_pretrained(HERE / "model")
model.eval()

LABELS = ["negative", "positive"]

app = FastAPI(title="ShopSense sentiment service")


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


@app.get("/health")
def health():
    return {"status": "ok", "service": "sentiment"}


@app.post("/sentiment")
def sentiment(req: SentimentRequest):
    enc = tok(req.text, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        probs = F.softmax(model(**enc).logits, dim=1)[0]
    top = int(probs.argmax())
    return {"label": LABELS[top], "confidence": round(float(probs[top]), 4)}
