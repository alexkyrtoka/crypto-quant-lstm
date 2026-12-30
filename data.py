"""Strict daily price ingestion and chronological window construction."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def read_prices(path: str | Path) -> pd.Series:
    frame = pd.read_csv(path)
    if not {"Date", "Close"}.issubset(frame.columns):
        raise ValueError("CSV must contain Date and Close columns.")
    dates = pd.to_datetime(frame["Date"], utc=True, errors="raise")
    if dates.isna().any() or (dates != dates.dt.normalize()).any():
        raise ValueError("Dates must be UTC calendar days at midnight.")
    close = pd.to_numeric(frame["Close"], errors="raise").to_numpy(float)
    series = pd.Series(close, index=pd.DatetimeIndex(dates).tz_convert(None),
                       name="Close").sort_index()
    if not len(series) or not np.isfinite(series).all() or (series <= 0).any():
        raise ValueError("Close prices must be finite and strictly positive.")
    if series.index.has_duplicates:
        raise ValueError("Duplicate dates.")
    if len(series) > 1 and not (series.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("Missing daily observations; repair the source explicitly.")
    return series


def split_indices(n: int, lookback: int, max_horizon: int,
                  train_fraction: float = .70, val_fraction: float = .15) -> tuple[int, int]:
    if not 0 < train_fraction < 1 or not 0 < val_fraction < 1 or train_fraction + val_fraction >= 1:
        raise ValueError("Invalid split fractions.")
    train_end = int(n * train_fraction)
    val_end = int(n * (train_fraction + val_fraction))
    if train_end < lookback + 20 or val_end - train_end < 10 or n - val_end < max_horizon:
        raise ValueError("Insufficient history for train, validation and requested horizons.")
    return train_end, val_end


def fit_scaler(prices: np.ndarray, train_end: int) -> MinMaxScaler:
    return MinMaxScaler().fit(np.log(prices[:train_end]).reshape(-1, 1))


def windows(z: np.ndarray, lookback: int, start: int, end: int):
    """Targets in [start,end); each input stops immediately before its target."""
    positions = np.arange(max(start, lookback), end)
    if len(positions) == 0:
        raise ValueError("No eligible targets.")
    x = np.stack([z[t-lookback:t] for t in positions])
    return x[:, :, None], z[positions, None], positions


def synthetic_prices(n: int = 650, seed: int = 42) -> pd.Series:
    """Artificial random walk with cyclical drift. Not market data."""
    rng = np.random.default_rng(seed)
    increments = .0004 + .003 * np.sin(np.arange(n) / 19) + rng.normal(0, .025, n)
    return pd.Series(100 * np.exp(np.cumsum(increments)),
                     index=pd.date_range("2020-01-01", periods=n, freq="D"), name="Close")
