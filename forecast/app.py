import json
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException
from model import SeqModel
from pydantic import BaseModel, Field, FiniteFloat

HERE = Path(__file__).parent
meta = json.loads((HERE / "meta.json").read_text())
MEAN, STD, WINDOW = meta["mean"], meta["std"], meta["window"]

models = {}
for kind in ("rnn", "lstm"):
    m = SeqModel(kind)
    m.load_state_dict(torch.load(HERE / f"{kind}.pt", map_location="cpu"))
    m.eval()
    models[kind] = m

app = FastAPI(title="ShopSense forecast service")


class ForecastRequest(BaseModel):
    history: list[FiniteFloat] = Field(..., description=f"last {WINDOW} daily sales values")
    model: Literal["rnn", "lstm"] = "lstm"
    days: int = Field(1, ge=1, le=14)


@app.get("/health")
def health():
    return {"status": "ok", "service": "forecast", "window": WINDOW}


@app.post("/forecast")
def forecast(req: ForecastRequest):
    if len(req.history) != WINDOW:
        raise HTTPException(status_code=400,
                            detail=f"history must contain exactly {WINDOW} values")
    if any(v < 0 for v in req.history):
        raise HTTPException(400, "Gross sales must be nonnegative")
    seq = [(v - MEAN) / STD for v in req.history]
    preds = []
    with torch.no_grad():
        for _ in range(req.days):
            x = torch.tensor(seq[-WINDOW:], dtype=torch.float32).view(1, WINDOW, 1)
            nxt = models[req.model](x).clamp_min(-MEAN / STD).item()
            seq.append(nxt)
            preds.append(round(nxt * STD + MEAN, 2))
    return {"model": req.model, "forecast": preds}
