import json
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from base.image_input import read_image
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

# ---- Indian car catalog (catalog.json) ----
CATALOG = json.loads((HERE / "catalog.json").read_text(encoding="utf-8"))
CAR_PROMPTS = [f"a photo of a {c.get('prompt', c['label'])}" for c in CATALOG]
# things that are not cars, so an unrelated photo is not forced onto a catalog car
NOT_CAR = [
    "a photo of a truck", "a photo of a motorcycle", "a photo of a bus",
    "a photo of a bicycle", "a photo of a person", "a photo of an animal",
    "a photo of a building", "a photo of a road", "a photo of food",
    "a photo of a room", "a photo of a phone", "a photo of clothes",
]


def unit_features(output):
    # Transformers 5 returns projected features in pooler_output, 4 returns a tensor.
    features = getattr(output, "pooler_output", output)
    return features / features.square().sum(dim=-1, keepdim=True).sqrt()


@torch.inference_mode()
def encode_prompts():
    tokens = processor.tokenizer(CAR_PROMPTS + NOT_CAR, padding=True, return_tensors="pt")
    return unit_features(model.get_text_features(
        input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"]
    ))


# Keep the non-car rows after the catalog rows for the rejection check below.
TEXT_FEATURES = encode_prompts()


@torch.inference_mode()
def car_logits(pixel_values):
    images = unit_features(model.get_image_features(pixel_values=pixel_values))
    return ((TEXT_FEATURES @ images.T) * model.logit_scale.exp()).T


app = FastAPI(title="ShopSense CLIP service")


@app.get("/health")
def health():
    return {"status": "ok", "service": "clip", "catalog_size": len(CATALOG)}


@app.post("/classify")
def classify(file: UploadFile = File(...), labels: str = Form("")):
    names = [x.strip() for x in labels.split(",") if x.strip()] or DEFAULT_LABELS
    names = list(dict.fromkeys(names))
    if len(names) < 2:
        raise HTTPException(status_code=400, detail="Give at least 2 labels")
    if len(names) > 50:
        raise HTTPException(status_code=400, detail="Use at most 50 labels")
    img = read_image(file)

    prompts = [f"a photo of a {n}" for n in names]
    inputs = processor(text=prompts, images=img, return_tensors="pt", padding=True)
    with torch.no_grad():
        probs = model(**inputs).logits_per_image.softmax(dim=1)[0]
    top = probs.topk(min(5, len(names)))
    return {"results": [
        {"label": names[i], "confidence": round(float(p), 4)}
        for p, i in zip(top.values, top.indices)
    ]}


@app.get("/makes")
def makes():
    return {"makes": sorted({car["make"] for car in CATALOG})}


@app.post("/cars")
def cars(file: UploadFile = File(...), make: str = Form("")):
    n = len(CATALOG)
    if n == 0:
        raise HTTPException(status_code=503, detail="The car catalog is empty")
    make = make.strip()
    if make and make not in makes()["makes"]:
        raise HTTPException(400, "Choose a make from the catalog.")
    img = read_image(file)
    pixels = processor.image_processor(img, return_tensors="pt")["pixel_values"]
    return rank_cars(car_logits(pixels)[0], make)


def rank_cars(logits, make=""):
    n = len(CATALOG)
    if int(logits.argmax()) >= n:
        return {"matches": [], "catalog_size": n,
                "message": "No clear catalog car. Try an exterior photo with one car in view."}

    # Keep scores relative to the full catalog. A make hint must not inflate confidence.
    probs = logits[:n].softmax(dim=0)
    indices = [i for i, car in enumerate(CATALOG) if not make or car["make"] == make]
    ranked = probs[indices].topk(min(3, len(indices)))
    matches = [{"confidence": round(float(p), 4), "car": CATALOG[indices[int(i)]]}
               for p, i in zip(ranked.values, ranked.indices)]
    reasons = []
    if make and CATALOG[int(probs.argmax())]["make"] != make:
        reasons.append("The strongest visual match is a different make.")
    if n == 1 or float(ranked.values[0]) < max(0.15, min(0.5, 5.0 / n)):
        reasons.append("The leading match has limited support.")
    if len(matches) > 1:
        margin = float(ranked.values[0] - ranked.values[1])
        if margin < max(0.03, min(0.15, 2.0 / n)):
            reasons.append("The first two cars have very similar scores.")
    return {"matches": matches, "uncertain": bool(reasons), "reasons": reasons,
            "catalog_size": n}
