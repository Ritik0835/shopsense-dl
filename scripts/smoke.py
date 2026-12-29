"""Exercise the running ShopSense dashboard and APIs via one public entry point."""
import csv
import json
import math
import sys
from pathlib import Path

import httpx

root = Path(__file__).resolve().parents[1]


def check(client):
    def request(method, path, **kwargs):
        response = client.request(method, path, **kwargs)
        response.raise_for_status()
        print(method, path, response.status_code)
        return response

    assert "ShopSense" in request("GET", "/").text
    for asset in ("style.css", "app.js", "reviews.csv"):
        request("GET", "/" + asset)
    for name in ("resnet", "clip", "forecast", "sentiment"):
        health = request("GET", f"/{name}/health").json()
        assert health["status"] == "ok" and health["service"] == name, health

    sample = json.loads((root / "forecast/sample.json").read_text())
    for model in ("rnn", "lstm"):
        result = request("POST", "/forecast/forecast", json={**sample, "model": model, "days": 14}).json()
        assert result["model"] == model and len(result["forecast"]) == 14
        assert all(math.isfinite(x) and x >= 0 for x in result["forecast"])

    review = request("POST", "/sentiment/sentiment", json={"text": "Excellent battery life!"}).json()
    assert review["label"] in ("positive", "negative") and 0 <= review["confidence"] <= 1
    data = (root / "ui/reviews.csv").read_bytes()
    batch = request("POST", "/sentiment/batch", files={"file": ("reviews.csv", data)}).json()
    assert len(batch["reviews"]) == batch["positive"] + batch["negative"] == len(
        list(csv.DictReader(data.decode().splitlines()))
    )

    files = {"file": ("photo.png", (root / "docs/car-finder.png").read_bytes(), "image/png")}
    cnn = request("POST", "/resnet/predict", files=files).json()
    assert len(cnn["results"]) == 5
    labels = ",".join(x["label"] for x in cnn["results"]) + ",car"
    clip = request("POST", "/clip/classify", files=files, data={"labels": labels}).json()
    assert len(clip["results"]) == 5
    assert "Tata" in request("GET", "/clip/makes").json()["makes"]
    cars = request("POST", "/clip/cars", files=files, data={"make": "Tata"}).json()
    assert cars["matches"] or cars.get("message")
    assert all(x["car"]["make"] == "Tata" for x in cars["matches"])
    assert client.post("/clip/cars", files={"file": ("bad.jpg", b"invalid")}).status_code == 400


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run Python without -O so assertions are enabled")
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
    with httpx.Client(base_url=url, timeout=120) as client:
        check(client)
    print("ShopSense smoke checks passed")
