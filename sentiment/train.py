import torch
from data import MODEL, get_loaders
from transformers import AutoModelForSequenceClassification

EPOCHS = 2


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for batch in loader:
            logits = model(input_ids=batch["input_ids"],
                           attention_mask=batch["attention_mask"]).logits
            correct += (logits.argmax(1) == batch["label"]).sum().item()
            total += batch["label"].size(0)
    return correct / total


def main():
    train_loader, test_loader, tok = get_loaders()
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for step, batch in enumerate(train_loader, 1):
            opt.zero_grad()
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["label"])
            out.loss.backward()
            opt.step()
            if step % 20 == 0:
                print(f"epoch {epoch} | step {step}/{len(train_loader)} | loss {out.loss.item():.4f}")
        acc = evaluate(model, test_loader)
        print(f"epoch {epoch} | test_acc {acc:.4f}")

    model.save_pretrained("sentiment/model")
    tok.save_pretrained("sentiment/model")
    print("saved sentiment/model")


if __name__ == "__main__":
    main()
