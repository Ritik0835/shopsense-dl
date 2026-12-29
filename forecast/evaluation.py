"""Rolling forecasts from chronological test windows in normalized units."""

import torch

HORIZONS = (1, 3, 7, 14)


@torch.inference_mode()
def rollout(predict, history, days):
    """Advance each window with predictions only, as in the forecast API."""
    predictions = []
    for _ in range(days):
        step = predict(history)
        predictions.append(step)
        history = torch.cat((history[:, 1:], step.unsqueeze(-1)), dim=1)
    return torch.cat(predictions, dim=1)


def evaluate(predictions, targets, std):
    """Score day h against its own target and convert errors to sales units."""
    results = {}
    for h in HORIZONS:
        actual = targets[h - 1:, 0]
        if not len(actual):
            raise ValueError(f"Need at least {h} test days")
        errors = (predictions[:len(actual), h - 1] - actual) * std
        results[h] = {
            "count": len(actual),
            "mae": errors.abs().mean().item(),
            "rmse": errors.square().mean().sqrt().item(),
        }
    return results
