from pathlib import Path

import torch
import torch.nn.functional as F
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).parent
tok = AutoTokenizer.from_pretrained(HERE / "model")
model = AutoModelForSequenceClassification.from_pretrained(HERE / "model")
model.eval()

LABELS = ["negative", "positive"]

app = FastAPI(title="ShopSense sentiment service")


class SentimentRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    text: str = Field(..., min_length=1, max_length=5000)


@app.get("/health")
def health():
    return {"status": "ok", "service": "sentiment"}


@app.post("/sentiment")
def sentiment(req: SentimentRequest):
    # Count before truncation, including the special tokens used during training.
    limit = 128
    truncated = len(tok(req.text, verbose=False)["input_ids"]) > limit
    enc = tok(req.text, truncation=True, max_length=limit, return_tensors="pt")
    with torch.no_grad():
        probs = F.softmax(model(**enc).logits, dim=1)[0]
    top = int(probs.argmax())
    return {"label": LABELS[top], "confidence": round(float(probs[top]), 4),
            "truncated": truncated}
