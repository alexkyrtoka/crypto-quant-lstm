# Executed synthetic-data demonstration

**Not market data. No investment or trading inference.**

Command: `python -m quantforecast --demo --output demo_results`

Seed: 42. Observations: 650. Best validation epoch: 100. Each horizon has 39 common rolling origins.

Training: 2020-01-01 to 2021-03-29; validation: 2021-03-30 to 2021-07-05; test: 2021-07-06 to 2021-10-11.

## RMSE in synthetic price units

| Days | RandomWalk | MovingAverage | LocalDrift | RidgeAR | LSTM |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.56 | 4.95 | 2.76 | 2.84 | 3.43 |
| 7 | 6.31 | 6.98 | 8.48 | 5.92 | 14.77 |
| 30 | 15.32 | 16.64 | 24.21 | 14.89 | 43.21 |
| 60 | 18.75 | 19.78 | 44.99 | 17.21 | 46.92 |

The LSTM did not beat the random-walk benchmark at any tested horizon in this seeded demonstration. This negative result is retained deliberately. RidgeAR achieved lower RMSE than random walk at 7, 30 and 60 days in this one simulation, which is not proof of generalization. All results above are derived from the adjacent metrics.csv file.

![Forecast plot](forecast.png)

![RMSE by horizon](horizon_rmse.png)

## Verification

The NumPy backend and pipeline were executed locally. All nine unit tests passed. The Keras backend was not run because TensorFlow was not available in the execution environment.
