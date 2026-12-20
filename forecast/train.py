import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from data import get_data
from model import SeqModel

EPOCHS = 30
WINDOW = 30


def train_model(kind, loader):
    torch.manual_seed(0)
    model = SeqModel(kind)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    loss_fn = nn.MSELoss()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item()
        if epoch % 10 == 0:
            print(f"{kind} | epoch {epoch} | loss {running / len(loader):.4f}")
    return model


def metrics(pred, true):
    err = pred - true
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean()))}


def main():
    loader, Xte, yte, mean, std = get_data(window=WINDOW)
    true = yte.numpy().ravel() * std + mean
    preds, results = {}, {}

    for kind in ("rnn", "lstm"):
        model = train_model(kind, loader)
        model.eval()
        with torch.no_grad():
            preds[kind] = model(Xte).numpy().ravel() * std + mean
        results[kind] = metrics(preds[kind], true)
        torch.save(model.state_dict(), f"forecast/{kind}.pt")

    naive = Xte[:, -1, 0].numpy() * std + mean   # yesterday's value
    results["naive"] = metrics(naive, true)

    print("\nmodel  |   MAE  |  RMSE")
    for name, m in results.items():
        print(f"{name:6} | {m['mae']:6.2f} | {m['rmse']:6.2f}")

    with open("forecast/meta.json", "w") as f:
        json.dump({"mean": mean, "std": std, "window": WINDOW}, f)

    n = 100
    plt.figure(figsize=(10, 4))
    plt.plot(true[:n], label="actual", color="black")
    plt.plot(preds["rnn"][:n], label="RNN")
    plt.plot(preds["lstm"][:n], label="LSTM")
    plt.title("Sales forecast on test data (first 100 days)")
    plt.xlabel("day")
    plt.ylabel("sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig("forecast/comparison.png", dpi=120)
    print("saved forecast/comparison.png")


if __name__ == "__main__":
    main()
