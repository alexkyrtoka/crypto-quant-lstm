# Cryptocurrency Price Forecasting with LSTM
[![Tests](https://github.com/alexkyrtoka/crypto-quant-lstm/actions/workflows/tests.yml/badge.svg)](https://github.com/alexkyrtoka/crypto-quant-lstm/actions/workflows/tests.yml)

**Oleksii Kyrtoka · Applied Mathematics · Research portfolio**

A modern, reproducible reconstruction of my 2022 BSc thesis at Odesa Polytechnic National University: *Development of an Algorithm and Software for Cryptocurrency Price Forecasting Using an LSTM Neural Network* (supervisor: Marina Polyakova). The original experiment investigated SOL/USD daily close prices. This repository retains the original 10-observation lookback, 10-unit recurrent layer, linear output, Adam optimizer, MSE loss, batch size of 10 and recursive 60-day forecasting objective, while correcting the evaluation design.

## Research question

Does a small LSTM improve out-of-sample cryptocurrency price forecasts over simple time-series baselines? The answer is empirical, not assumed. Forecast accuracy is not equivalent to a profitable trading strategy.

## Quick start

Python 3.11 or 3.12 recommended. No exchange account or API credentials are required. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate     # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m quantforecast --demo --output runs/demo
```

The demonstration generates **synthetic** prices from a seeded stochastic process. It verifies the pipeline; it is not a financial-market experiment.

### Evaluate market prices

Export a daily historical price CSV from a data provider you are authorized to use. Place it in `data/SOL-USD.csv` (not tracked by Git). Required fields:

```csv
Date,Close
2020-04-15,0.95
2020-04-16,1.03
```

The two rows above are illustrative format examples, not verified historical prices. The input must contain enough continuous daily observations for all splits and requested horizons. With default splits, at least 400 daily observations are needed for a 60-day test horizon; more data is strongly recommended. Dates are interpreted as UTC midnight, duplicate dates, missing days and nonpositive/nonfinite prices are rejected. Use completed daily bars only and document your source, asset/pair, date range and currency.

```bash
python -m quantforecast --csv data/SOL-USD.csv --output runs/sol
python -m quantforecast --csv data/BTC-USD.csv --output runs/btc
python -m quantforecast --csv data/ETH-USD.csv --output runs/eth
```

Use a new empty output directory on every run. For faster exploration, add `--epochs 15 --horizons 1 7 30 --stride 5`. Do not tune using the final test results.

### Optional TensorFlow / Keras backend

The NumPy backend implements the four gates, backpropagation through time, gradient clipping and Adam, so the full experiment can run without TensorFlow. Keras is also supported to preserve the original research workflow.

```bash
python -m pip install -r requirements-keras.txt
python -m quantforecast --csv data/SOL-USD.csv --backend keras --output runs/sol-keras
```

Both backends use a standard tanh LSTM rather than the original ReLU cell; they are functionally equivalent in architecture, not numerically identical. TensorFlow execution requires a compatible installation.

## Methodology

1. Validate daily closes and sort chronologically. Split 70% training / 15% validation / 15% test (no shuffle).
2. Transform price to log price and fit the MinMax scaler **only** on the training segment. Validation and test values may fall outside [0, 1].
3. Build causal sliding windows: the prior 10 observations predict the following observation. Validation windows may use already observed training history, but their targets never appear in training.
4. Train an LSTM with MSE and Adam. Choose weights by validation loss, restoring best weights. Fit the ridge autoregression only on the training windows. No refit, architecture selection or test-driven tuning occurs.
5. Evaluate a fixed-fit rolling-origin protocol: start at the last validation observation; advance by one day (configurable). Each origin uses only history available on that date. Generate recursive paths without seeing future observations. All models and horizons share identical origins; only origins with complete maximum-horizon test targets are included.
6. Invert scaling once, exponentiate to original price units, then evaluate actual vs. predicted values.

The original 60-day recursive model is now assessed at 1, 7, 30 and 60 days separately. One-day validation is used for early stopping; it does not optimize 60-day accuracy directly. This is a fixed-fit evaluation, not expanding-window retraining.

### Benchmarks

| Model | Forecast rule |
|---|---|
| RandomWalk | Last observed price for all horizons; primary benchmark |
| MovingAverage | Mean of the last lookback raw closes, held constant |
| LocalDrift | Extrapolate the average log-price change over the last lookback observations |
| RidgeAR | Ridge autoregression over scaled log prices; recursive prediction |
| LSTM | Recurrent model over scaled log prices; recursive prediction |

Metrics: MAE and RMSE in input currency, MAPE (%), directional accuracy relative to the forecast origin, and RMSE skill = 1 − RMSE(model) / RMSE(RandomWalk). Positive skill beats the random walk; negative skill does not. Random walk predicts no price change. Ties count as correct only if the observed move is also zero. Skill is undefined when the benchmark RMSE is zero.

## Results and reproducibility

**No real-market performance claim is made.** The original market CSV was not provided with the thesis, so original published error figures are not treated as verified. The included [demo results](demo_results/README.md) contain executed synthetic-data results only. Models can perform worse than simple baselines. See the run metadata for exact settings and dependency versions.

Each run writes:
- `predictions.csv`: model, origin, target, horizon, actual and forecast.
- `metrics.csv`: per-model and per-horizon comparisons and sample counts.
- `training_history.csv`: train and validation loss.
- `forecast.png` and `horizon_rmse.png`: diagnostic plots.
- `run.json`: split dates, seed, parameters, dataset type, input hash and versions.
- `lstm_weights.npz` (NumPy) or `lstm.keras` (Keras): learned weights/model; scaling parameters are in the metadata.

## Repository layout

```text
quantforecast/       # ingestion, models, evaluation, CLI
tests/               # causality, numerical gradients, validation, metrics
data/                # sample CSV schema (not market data)
docs/                # thesis reconstruction and methodological limitations
demo_results/        # actual executed synthetic experiment
.github/workflows/   # CI tests and smoke run
requirements.txt
requirements-keras.txt
```

## Limitations & research extensions

Daily close-only models omit volume, funding, liquidity, fees, bid/ask spread and order-book features. Overlapping forecast horizons are correlated; reported point metrics are descriptive, not independent statistical tests. Market regime changes and recursive error accumulation can make forecasts unreliable. A broader research study should include multiple market regimes/assets, prespecified evaluation windows, expanding-window retraining, ARIMA/volatility benchmarks, uncertainty intervals and transaction-cost-aware strategy tests. No backtest, investment return, Sharpe ratio or live trading claim is included.

## Academic provenance

- Kyrtoka, O. (2022). *Розробка алгоритму та програми прогнозування курсу криптовалюти із застосуванням нейронної мережі LSTM*. Bachelor's qualification work, specialty 113 Applied Mathematics, Odesa Polytechnic National University. Reconstruction from Appendix A.
- See [reconstruction notes](docs/reconstruction.md) for the changes from the original methodology.

Research software for educational and analytical purposes; not an investment recommendation. The portfolio owner should review the project and choose a license before public release.
