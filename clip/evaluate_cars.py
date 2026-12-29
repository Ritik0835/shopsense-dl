"""Evaluate model families on local photos, with and without a correct make hint."""
import argparse
import csv
from pathlib import Path

from PIL import Image

from .app import CATALOG, car_logits, processor, rank_cars


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path, help="CSV with filename and car_id columns")
    parser.add_argument("photos", type=Path)
    args = parser.parse_args()
    catalog = {car["id"]: car for car in CATALOG}
    with args.manifest.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["filename"] for r in rows}) != len(rows):
        raise ValueError("Supply at least one photo and no duplicate filenames")

    results = {"image": [], "correct make": []}
    for row in rows:
        expected = row["car_id"]
        make = catalog[expected]["make"]
        with Image.open(args.photos / row["filename"]) as image:
            pixels = processor.image_processor(image.convert("RGB"), return_tensors="pt")["pixel_values"]
        logits = car_logits(pixels)[0]
        for mode, hint in (("image", ""), ("correct make", make)):
            result = rank_cars(logits, hint)
            ids = [match["car"]["id"] for match in result["matches"]]
            results[mode].append((expected in ids[:1], expected in ids,
                                  result.get("uncertain", False), not ids))

    print(f"{len(rows)} photos, {len({r['car_id'] for r in rows})} catalog entries")
    for mode, outcomes in results.items():
        first, three, uncertain, rejected = map(sum, zip(*outcomes))
        print(f"{mode}: top-1 {first/len(rows):.1%}, top-3 {three/len(rows):.1%}, "
              f"uncertain {uncertain}, rejected {rejected}")


if __name__ == "__main__":
    main()
