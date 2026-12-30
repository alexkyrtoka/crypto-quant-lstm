"""Fixed-fit rolling-origin evaluation on strictly held-out target dates."""
import numpy as np
import pandas as pd
from .models import baseline_paths, recursive_path


def rolling_forecasts(series, test_start, horizons, lookback, scaler, models, stride=1):
    values = series.to_numpy()
    rows = []
    max_h = max(horizons)
    # Every model and horizon uses identical origins, all targets within test.
    for origin in range(test_start-1, len(values)-max_h, stride):
        history = values[:origin+1]
        paths = baseline_paths(history, max_h, lookback)
        paths.update({name: recursive_path(model, history, lookback, max_h, scaler)
                      for name, model in models.items()})
        for name, path in paths.items():
            if not np.isfinite(path).all() or (path <= 0).any():
                raise FloatingPointError(f"Invalid forecast from {name}.")
            for h in horizons:
                rows.append({"model": name, "origin_date": series.index[origin],
                             "target_date": series.index[origin+h], "horizon": h,
                             "origin_close": values[origin], "actual": values[origin+h],
                             "prediction": float(path[h-1])})
    return pd.DataFrame(rows)


def metrics(predictions):
    rows = []
    for (name, h), g in predictions.groupby(["model", "horizon"], sort=True):
        err = g.prediction - g.actual
        rows.append({"model": name, "horizon": h, "n": len(g),
                     "MAE": float(np.abs(err).mean()),
                     "RMSE": float(np.sqrt(np.mean(err**2))),
                     "MAPE_pct": float(100*np.mean(np.abs(err/g.actual))),
                     "direction_accuracy_pct": float(100*np.mean(
                         np.sign(g.prediction-g.origin_close) == np.sign(g.actual-g.origin_close)))})
    result = pd.DataFrame(rows)
    rw = result[result.model == "RandomWalk"].set_index("horizon").RMSE
    result["RMSE_skill_vs_random_walk"] = [
        float(1-r/rw[h]) if rw[h] > 0 else np.nan
        for r,h in zip(result.RMSE,result.horizon)]
    return result
