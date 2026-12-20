from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset


def generate_sales(n_days=1095, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    sales = (100 + 0.05 * t
             + 15 * np.sin(2 * np.pi * t / 7)
             + 25 * np.sin(2 * np.pi * t / 365)
             + rng.normal(0, 5, n_days))
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
    return pd.DataFrame({"date": dates, "sales": sales})


def load_series(path="data/sales.csv"):
    p = Path(path)
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        generate_sales().to_csv(p, index=False)
    return pd.read_csv(p)["sales"].values.astype("float32")


def make_windows(series, window):
    X = np.stack([series[i:i + window] for i in range(len(series) - window)])
    y = series[window:]
    return X[..., None], y[:, None]


def get_data(window=30, batch_size=32, split=0.8):
    series = load_series()
    cut = int(len(series) * split)
    # normalise with TRAIN statistics only, so nothing leaks from the test period
    mean, std = series[:cut].mean(), series[:cut].std()
    X, y = make_windows((series - mean) / std, window)
    n_train = cut - window
    Xtr, ytr = X[:n_train], y[:n_train]
    Xte, yte = X[n_train:], y[n_train:]
    train_loader = DataLoader(
        TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)),
        batch_size=batch_size, shuffle=True)
    return train_loader, torch.tensor(Xte), torch.tensor(yte), float(mean), float(std)
