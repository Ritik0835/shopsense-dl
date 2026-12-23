import json
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "clip/catalog.json")
cars = json.loads(path.read_text(encoding="utf-8"))

REQUIRED = ["id", "label", "make", "model", "generation", "years", "body",
            "current_price", "variants", "verified", "source"]
PRICE_REQUIRED = ["type", "city", "min_inr", "max_inr", "checked_on"]
VARIANT_REQUIRED = ["name", "engine", "cc", "power", "torque", "gearbox", "price_inr"]

problems = []
seen = set()
for c in cars:
    cid = c.get("id", "<no id>")
    for key in REQUIRED:
        if key not in c:
            problems.append(f"{cid}: missing '{key}'")
    if cid in seen:
        problems.append(f"{cid}: duplicate id")
    seen.add(cid)

    price = c.get("current_price") or {}
    for key in PRICE_REQUIRED:
        if key not in price:
            problems.append(f"{cid}: current_price missing '{key}'")
    if price.get("min_inr", 0) <= 0 or price.get("max_inr", 0) < price.get("min_inr", 0):
        problems.append(f"{cid}: price range looks wrong")

    if not c.get("variants"):
        problems.append(f"{cid}: no variants")
    for v in c.get("variants", []):
        for key in VARIANT_REQUIRED:
            if key not in v:
                problems.append(f"{cid}: variant '{v.get('name', '?')}' missing '{key}'")
        if v.get("cc", 0) <= 0 or v.get("price_inr", 0) <= 0:
            problems.append(f"{cid}: variant '{v.get('name', '?')}' has cc or price of 0")

verified = sum(1 for c in cars if c.get("verified"))
print(f"{len(cars)} cars, {verified} verified, {len(cars) - verified} unverified")
if problems:
    print("PROBLEMS:")
    for p in problems:
        print(" -", p)
    sys.exit(1)
print("catalog OK")
