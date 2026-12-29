from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset


RETAIL = Path(__file__).with_name("retail.csv")


def load_series(path=RETAIL):
    frame = pd.read_csv(path, parse_dates=["date"])
    dates = pd.DatetimeIndex(frame["date"])
    if not dates.equals(pd.date_range(dates.min(), periods=len(frame), freq="D")):
        raise ValueError("Sales must have one row per consecutive day, oldest first")
    sales = frame["sales"].to_numpy(dtype="float32")
    if not np.isfinite(sales).all() or (sales < 0).any():
        raise ValueError("Gross sales must be finite and nonnegative")
    return sales


def make_windows(series, window):
    X = np.stack([series[i:i + window] for i in range(len(series) - window)])
    y = series[window:]
    return X[..., None], y[:, None]


def get_data(window=30, batch_size=32, split=0.8, path=RETAIL):
    series = load_series(path)
    cut = int(len(series) * split)
    if cut <= window or len(series) - cut < 14:
        raise ValueError("Need a full training window and at least 14 test days")
    # normalise with TRAIN statistics only, so nothing leaks from the test period
    mean, std = series[:cut].mean(), series[:cut].std()
    if std == 0:
        raise ValueError("Training sales must vary")
    X, y = make_windows((series - mean) / std, window)
    n_train = cut - window
    Xtr, ytr = X[:n_train], y[:n_train]
    Xte, yte = X[n_train:], y[n_train:]
    train_loader = DataLoader(
        TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)),
        batch_size=batch_size, shuffle=True)
    return train_loader, torch.tensor(Xte), torch.tensor(yte), float(mean), float(std)
