import json
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "clip/catalog.json")
cars = json.loads(path.read_text(encoding="utf-8"))

REQUIRED_NAME_ONLY = ["id", "label", "make", "model", "body", "source"]
REQUIRED = ["id", "label", "make", "model", "generation", "years", "body",
            "current_price", "variants", "verified", "source"]
PRICE_REQUIRED = ["type", "city", "min_inr", "max_inr", "checked_on"]
VARIANT_REQUIRED = ["name", "engine", "cc", "power", "torque", "gearbox", "price_inr"]

problems = []
warnings = []
seen = set()
prompts = set()
full = name_only = engine_only = 0
for c in cars:
    cid = c.get("id", "<no id>")
    if cid in seen:
        problems.append(f"{cid}: duplicate id")
    seen.add(cid)
    prompt = " ".join(c.get("prompt", c.get("label", "")).casefold().split())
    if not prompt or prompt in prompts:
        problems.append(f"{cid}: missing or duplicate recognition prompt")
    prompts.add(prompt)
    engine = c.get("manufacturer_engine")
    if engine is not None:
        sizes = engine.get("cc", [])
        if not sizes or any(type(cc) is not int or cc <= 0 for cc in sizes):
            problems.append(f"{cid}: invalid manufacturer displacement")
        if not engine.get("url", "").startswith("https://"):
            problems.append(f"{cid}: missing manufacturer source")
        if any(v.get("cc") not in sizes for v in c.get("variants", [])):
            problems.append(f"{cid}: variant displacement differs from manufacturer")

    if c.get("status") in {"name_only", "engine_only"}:
        if c["status"] == "engine_only":
            engine_only += 1
            if not engine:
                problems.append(f"{cid}: missing manufacturer engine data")
        else:
            name_only += 1
        for key in REQUIRED_NAME_ONLY:
            if key not in c:
                problems.append(f"{cid}: missing '{key}'")
        continue

    full += 1
    for key in REQUIRED:
        if key not in c:
            problems.append(f"{cid}: missing '{key}'")
    price = c.get("current_price") or {}
    for key in PRICE_REQUIRED:
        if key not in price:
            problems.append(f"{cid}: current_price missing '{key}'")
    if price.get("min_inr", 0) <= 0 or price.get("max_inr", 0) < price.get("min_inr", 0):
        problems.append(f"{cid}: price range looks wrong")
    if not c.get("variants"):
        problems.append(f"{cid}: no variants")
    for v in c.get("variants", []):
        vname = v.get("name", "?")
        for key in VARIANT_REQUIRED:
            if key not in v:
                problems.append(f"{cid}: variant '{vname}' missing '{key}'")
        if v.get("cc", 0) <= 0:
            problems.append(f"{cid}: variant '{vname}' has cc of 0")
        p = v.get("price_inr")
        if p is not None and p <= 0:
            problems.append(f"{cid}: variant '{vname}' has a price of 0 (use null if unknown)")
        if p is None:
            warnings.append(f"{cid}: variant '{vname}' has no price")
        for key in ("power", "torque", "gearbox"):
            if "not confirmed" in str(v.get(key, "")):
                warnings.append(f"{cid}: variant '{vname}' {key} not confirmed")

verified = sum(1 for c in cars if c.get("verified"))
print(f"{len(cars)} cars: {full} with specs, {engine_only} engine-only, {name_only} name-only, {verified} verified")
if warnings:
    print(f"{len(warnings)} gaps to fill in the cars with specs")
    for w in warnings:
        print(" -", w)
if problems:
    print("PROBLEMS:")
    for p in problems:
        print(" -", p)
    sys.exit(1)
print("catalog OK")
