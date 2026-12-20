# ShopSense DL



## Sales forecasting (RNN vs LSTM)
Trained on a synthetic daily sales series (trend + weekly + yearly seasonality + noise),
30-day window, 30 epochs, 80/20 chronological split.

| model | MAE | RMSE |
|-------|-----|------|
| naive (yesterday) | 9.25 | 11.07 |
| RNN   | 4.53 | 5.70 |
| LSTM  | 4.40 | 5.62 |

Both models halve the error of the naive baseline. The LSTM is slightly better,
but the gap is small on this short-window synthetic data.

![comparison](forecast/comparison.png)
