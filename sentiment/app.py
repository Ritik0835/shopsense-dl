import csv
import io
from pathlib import Path

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException, UploadFile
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


@torch.inference_mode()
def predict(texts):
    results = []
    for start in range(0, len(texts), 8):
        batch = texts[start:start + 8]
        lengths = [len(tok(text, verbose=False)["input_ids"]) for text in batch]
        enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
        probs = F.softmax(model(**enc).logits, dim=1)
        for row, length in zip(probs, lengths, strict=True):
            top = int(row.argmax())
            results.append({"label": LABELS[top], "confidence": round(float(row[top]), 4),
                            "truncated": length > 128})
    return results


@app.post("/sentiment")
def sentiment(req: SentimentRequest):
    return predict([req.text])[0]


def read_reviews(file):
    limit = 512 * 1024
    raw = file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, "Choose a CSV up to 512 KiB.")
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        headers = [name.strip().lower() for name in next(reader, [])]
        if headers.count("review") != 1:
            raise HTTPException(400, "Include exactly one column named review.")
        column = headers.index("review")
        texts = []
        for row in reader:
            if not row:
                continue
            if len(texts) >= 100:
                raise HTTPException(400, "Upload at most 100 reviews.")
            if len(row) != len(headers):
                raise HTTPException(400, f"Check the column count on line {reader.line_num}.")
            text = row[column].strip()
            if not 1 <= len(text) <= 5000:
                raise HTTPException(400, f"Line {reader.line_num} needs 1–5,000 review characters.")
            texts.append(text)
    except (UnicodeDecodeError, csv.Error):
        raise HTTPException(400, "Upload a valid UTF-8 CSV file.")
    if not texts:
        raise HTTPException(400, "Add at least one review below the header.")
    return texts


@app.post("/batch")
def batch_sentiment(file: UploadFile):
    texts = read_reviews(file.file)
    results = predict(texts)
    positive = sum(r["label"] == "positive" for r in results)
    return {"positive": positive, "negative": len(texts) - positive,
            "reviews": [{"text": text, **result} for text, result in zip(texts, results, strict=True)]}
