import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from data import RETAIL, get_data
from evaluation import HORIZONS, evaluate, rollout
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=RETAIL, help="Daily date,sales file (GBP)")
    args = parser.parse_args()
    loader, Xte, yte, mean, std = get_data(window=WINDOW, path=args.csv)
    true = yte.numpy().ravel() * std + mean
    predictors = {
        "last": lambda x: x[:, -1, :],
        "weekly": lambda x: x[:, -7, :],
    }
    for kind in ("rnn", "lstm"):
        model = train_model(kind, loader)
        model.eval()
        predictors[kind] = lambda x, m=model: m(x).clamp_min(-mean / std)
        torch.save(model.state_dict(), f"forecast/{kind}.pt")

    preds, results = {}, {}
    print("\nmodel    days    count     MAE    RMSE")
    for name, predict in predictors.items():
        forecast = rollout(predict, Xte, max(HORIZONS))
        preds[name] = forecast[:, 0].numpy() * std + mean
        results[name] = evaluate(forecast, yte, std)
        for h, m in results[name].items():
            print(f"{name:7} {h:5} {m['count']:8} {m['mae']:7.2f} {m['rmse']:7.2f}")

    with open("forecast/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")

    with open("forecast/meta.json", "w") as f:
        json.dump({"mean": mean, "std": std, "window": WINDOW}, f)

    n = len(true)
    plt.figure(figsize=(10, 4))
    plt.plot(true[:n], label="actual", color="black")
    plt.plot(preds["rnn"][:n], label="RNN")
    plt.plot(preds["lstm"][:n], label="LSTM")
    plt.title("Next-day gross sales forecasts (held-out days)")
    plt.xlabel("day")
    plt.ylabel("Gross sales (£)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("forecast/comparison.png", dpi=120)
    print("saved forecast/comparison.png")


if __name__ == "__main__":
    main()
