import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification

from data import MODEL, get_loaders


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    counts = torch.zeros(2, 2, dtype=torch.long)
    for batch in loader:
        actual = batch.pop("labels")
        predicted = model(**batch).logits.argmax(1)
        counts += torch.bincount(actual * 2 + predicted, minlength=4).view(2, 2)
    return {"accuracy": counts.trace().item() / counts.sum().item(),
            "confusion_matrix": counts.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=MODEL, help="SST-2 checkpoint or local copy")
    args = parser.parse_args()
    torch.manual_seed(42)
    train, test, tok = get_loaders(args.checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint)
    results = {"training_examples": len(train.dataset), "test_examples": len(test.dataset),
               "before": evaluate(model, test)}
    print(results)

    # One fixed epoch. Adapt the last transformer block and classification head on CPU.
    model.distilbert.requires_grad_(False)
    model.distilbert.transformer.layer[-1].requires_grad_(True)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-5)
    model.train()
    for step, batch in enumerate(train, 1):
        opt.zero_grad()
        loss = model(**batch).loss
        loss.backward()
        opt.step()
        if step % 10 == 0:
            print(f"step {step}/{len(train)} | loss {loss.item():.4f}")

    results["after"] = evaluate(model, test)
    print(results)
    model.save_pretrained("sentiment/model")
    tok.save_pretrained("sentiment/model")
    Path("sentiment/metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
