"""Run from the repository root with python -m clip.benchmark after clip/download.py."""

from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from PIL import Image

from .app import CAR_PROMPTS, NOT_CAR, TEXT_FEATURES, car_logits, model, processor


@torch.no_grad()
def main():
    # The previous implementation already tokenized prompts at startup.
    tokens = processor.tokenizer(CAR_PROMPTS + NOT_CAR, padding=True, return_tensors="pt")

    def original(pixels):
        return model(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"],
                     pixel_values=pixels).logits_per_image

    images = []
    for path in sorted(Path("docs").glob("*.png")):
        with Image.open(path) as image:
            images.append(processor.image_processor(image.convert("RGB"), return_tensors="pt").pixel_values)
    if not images:
        raise RuntimeError("Run from the project root with the docs screenshots available")

    # Warm both paths and verify all logits, rejection winner and car rankings.
    max_error = 0.
    for pixels in images:
        before, after = original(pixels), car_logits(pixels)
        torch.testing.assert_close(after, before, atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(after.argmax(1), before.argmax(1))
        n = len(CAR_PROMPTS)
        torch.testing.assert_close(after[:, :n].topk(3).indices, before[:, :n].topk(3).indices)
        max_error = max(max_error, (before - after).abs().max().item())

    print(f"{len(images)} images, {len(TEXT_FEATURES)} prompts, max logit change {max_error:g}")
    print(f"{torch.get_num_threads()} CPU threads, {TEXT_FEATURES.nbytes / 1024:.0f} KiB cache")
    timings = {original: [], car_logits: []}
    for i, pixels in enumerate(images * 4):
        order = (original, car_logits) if i % 2 == 0 else (car_logits, original)
        for fn in order:
            start = perf_counter()
            fn(pixels)
            timings[fn].append((perf_counter() - start) * 1000)
    old, new = median(timings[original]), median(timings[car_logits])
    print(f"{len(timings[original])} runs each, median {old:.1f} ms -> {new:.1f} ms ({old/new:.2f}x)")


if __name__ == "__main__":
    main()
