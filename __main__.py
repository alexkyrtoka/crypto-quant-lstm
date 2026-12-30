"""Command-line experiment runner."""
import argparse
from pathlib import Path
import json
import hashlib
import platform
import sys
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import read_prices, split_indices, fit_scaler, windows, synthetic_prices
from .models import NumpyLSTM, KerasLSTM, RidgeAR
from .evaluation import rolling_forecasts, metrics


def run(args):
    if args.lookback < 2 or min(args.horizons) < 1 or min(args.units, args.epochs, args.batch_size, args.patience, args.stride) < 1:
        raise ValueError("Positive settings required; lookback must be >= 2.")
    horizons = sorted(set(args.horizons))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Output directory must be empty to avoid mixing experiment results.")
    series = synthetic_prices(args.demo_days, args.seed) if args.demo else read_prices(args.csv)
    values = series.to_numpy()
    train_end, val_end = split_indices(len(values), args.lookback, max(horizons))
    scaler = fit_scaler(values, train_end)
    z = scaler.transform(np.log(values).reshape(-1,1)).ravel()
    x,y,_ = windows(z,args.lookback,0,train_end)
    xv,yv,_ = windows(z,args.lookback,train_end,val_end)
    model = (NumpyLSTM if args.backend == "numpy" else KerasLSTM)(args.units,args.seed)
    history = model.fit(x,y,xv,yv,epochs=args.epochs,batch_size=args.batch_size,patience=args.patience)
    models = {"LSTM": model, "RidgeAR": RidgeAR().fit(x,y)}
    forecasts = rolling_forecasts(series,val_end,horizons,args.lookback,scaler,models,args.stride)
    scores = metrics(forecasts)
    forecasts.to_csv(out/"predictions.csv",index=False)
    scores.to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(history).to_csv(out/"training_history.csv",index=False)
    if args.backend == "numpy":
        np.savez(out/"lstm_weights.npz",**model.p)
    else:
        model.model.save(out/"lstm.keras")
    metadata = {
        "data_kind": "SYNTHETIC — NOT MARKET EVIDENCE" if args.demo else "USER_SUPPLIED_CSV",
        "input_sha256": None if args.demo else hashlib.sha256(Path(args.csv).read_bytes()).hexdigest(),
        "settings": vars(args), "horizons": horizons, "n_observations": len(series),
        "train": [str(series.index[0].date()),str(series.index[train_end-1].date())],
        "validation": [str(series.index[train_end].date()),str(series.index[val_end-1].date())],
        "test": [str(series.index[val_end].date()),str(series.index[-1].date())],
        "scaler_log_min": float(scaler.data_min_[0]), "scaler_log_max": float(scaler.data_max_[0]),
        "best_epoch": min(history,key=lambda r:r["validation_mse_scaled"])["epoch"],
        "versions": {"python":platform.python_version(),"numpy":np.__version__,
                     "pandas":pd.__version__,"scikit-learn":sklearn.__version__,
                     "matplotlib":matplotlib.__version__},
    }
    if args.backend == "keras":
        metadata["versions"]["tensorflow"] = model.tf.__version__
    (out/"run.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    label = "SYNTHETIC DEMO" if args.demo else "Held-out CSV data"
    fig, ax = plt.subplots(figsize=(10,4.8))
    g = forecasts[forecasts.horizon == min(horizons)]
    actual = g[g.model=="RandomWalk"]
    ax.plot(actual.target_date,actual.actual,color="black",label="Actual",linewidth=2)
    for name, part in g.groupby("model"):
        ax.plot(part.target_date,part.prediction,label=name,alpha=.8,linewidth=1)
    ax.set(title=f"{label} | {min(horizons)}-day forecasts",ylabel="Close price")
    ax.legend(ncol=3,fontsize=8)
    fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(out/"forecast.png",dpi=160); plt.close(fig)
    fig,ax = plt.subplots(figsize=(8,4))
    for name, g in scores.groupby("model"):
        ax.plot(g.horizon,g.RMSE,marker="o",label=name)
    ax.set(title=f"{label} | error by horizon",xlabel="Horizon (days)",ylabel="RMSE")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(out/"horizon_rmse.png",dpi=160); plt.close(fig)
    print(label)
    print(scores.to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    return scores


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--csv",type=str)
    group.add_argument("--demo",action="store_true")
    p.add_argument("--output",required=True)
    p.add_argument("--backend",choices=["numpy","keras"],default="numpy")
    p.add_argument("--lookback",type=int,default=10)
    p.add_argument("--units",type=int,default=10)
    p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--batch-size",type=int,default=10)
    p.add_argument("--patience",type=int,default=12)
    p.add_argument("--horizons",type=int,nargs="+",default=[1,7,30,60])
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--demo-days",type=int,default=650)
    args=p.parse_args()
    try:
        run(args)
    except (ValueError,RuntimeError,FloatingPointError) as exc:
        print(f"Experiment failed: {exc}",file=sys.stderr)
        raise SystemExit(2) from exc

if __name__ == "__main__":
    main()
