# Reconstruction notes

Source: Appendix A of Oleksii Kyrtoka's 2022 bachelor's thesis (Odesa Polytechnic National University, Applied Mathematics). The source Word document contains a listing with collapsed whitespace; this is a clean reimplementation rather than a byte-identical restoration. The thesis document itself and its personal details are not redistributed.

| Original listing | Reconstructed version |
|---|---|
| CSV SOL-USD and Close prices | Validated CSV for any positive daily closing-price series; optional synthetic demo |
| MinMaxScaler fit on all observations | Fit only on training log prices |
| 90/10 split; test reused as validation | 70/15/15 chronological train/validation/test |
| Lookback 10, LSTM(10, activation='relu'), Dense(1) | Lookback 10, standard tanh LSTM(10), linear output; configurable |
| 100 epochs, batch size 10, MSE, Adam | Same defaults plus validation early stopping and clipped gradients |
| Window creation discards final eligible target and excludes preceding split context | Target-index-based windows retain every eligible target and preceding observed history |
| Inverse scaling performed twice on predictions before errors | Exactly one inverse transform, followed by exponentiation |
| Forecast of 60 future days with no observed target labels | Rolling historical origin/target pairs at 1, 7, 30 and 60 days |
| No same-split comparison | Random walk, trailing average, log drift, ridge regression |
| Notebook-style plot alignment by offsets | Actual target timestamps, predictions table, saved plots and run metadata |

The NumPy backend is a deliberately transparent implementation of the LSTM recurrence and its derivatives, not the original library code. The Keras option is the closer implementation to the original framework. Log-price modelling, tanh activation, gradient clipping and early stopping are engineering/research choices introduced in the reconstruction. No result from the original thesis is represented as independently reproduced.

## Leakage boundaries

- Train scaler, model and ridge parameters are fit exclusively on training observations.
- Validation selects LSTM weights using one-step validation MSE only.
- Test targets are never used in training or validation. Observations from earlier test dates may become available as later forecast context, which is valid in a rolling-origin design.
- For multi-step forecasts, intermediate predictions are recursively fed into the model; actual intermediate future prices are not used.
- All models use the same origins and target dates; the test sample is reduced to origins supporting the maximum forecast horizon.
- Forecasts are reported as price errors, not strategy returns. Directional accuracy alone does not establish trading profitability.

The original CSV, trained weights and exact original runtime were not supplied. A market-data reproduction and Keras-specific execution remain to be done.
