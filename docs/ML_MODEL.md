# Real-trace forecasting evaluation

## Data, time splits, and function groups

The real-trace experiments use the 14 daily invocation CSVs from Azure
Functions Trace 2019. By default they evaluate the twenty function IDs in
[`models/training/selected_functions.json`](../models/training/selected_functions.json),
five from each committed workload stratum. Invocation counts are already
minute-binned, so the forecast window is one minute (`W = 60 seconds`).
Functions absent from a daily file are treated as having zero invocations for
that day.

The chronological split is fixed:

| Purpose | Dataset days |
|---|---|
| Model fitting | 1-8 |
| Validation and feature importance | 9-11 |
| Final test | 12-14 |

Function IDs are deterministically assigned to disjoint 60/20/20 train,
validation, and test groups using the selected split seed. No function's
target rows occur in more than one group. For validation and test functions,
earlier days may be used as observed history when constructing causal input
features; those rows are never used to fit the ML models. At each forecast
minute, all methods use only earlier counts. Subsequent windows use actual
previously observed counts, making the test a one-step-ahead walk-forward
evaluation rather than a fixed-origin multi-step forecast.

## Forecast methods and metrics

The statistical baselines are persistence, EWMA, seasonal-naive, and a
seasonal profile. Seasonal-naive chooses its period from the strongest
positive autocorrelation lag in the function's history available before the
evaluation period; it does not receive a hand-specified period. The seasonal
profile averages the same minute-of-day from prior days only, falling back to
persistence when no such history exists.

The ML estimator is scikit-learn histogram gradient boosting with quantile
loss. The training script fits q50, q90, and q95 models. It also fits q50
ablation models using (1) lags only, (2) lags plus rolling mean/std/max
statistics, and (3) those features plus sine/cosine hour-of-day features.
Feature importance is estimated by shuffling each full-model feature on the
validation set and measuring the increase in MAE.

The test and validation CSVs report:

- MAE, sMAPE, and RMSE of the q50/point forecast.
- MAE divided by the empirical Poisson rate-noise floor
  `mean(sqrt(actual_rate / W))`, where actual rate estimates lambda.
- Pinball loss and empirical coverage for q50, q90, and q95.
- A `q90_miscalibrated` flag when coverage differs from 0.90 by more than
  five percentage points.
- Burst-window MAE and RMSE. For each function, burst windows are its
  positive-traffic windows at or above that split's 90th percentile.

Baseline quantile forecasts use Poisson quantiles around their predicted
mean rate. The resulting coverage is measured, not assumed; the trace may be
overdispersed relative to a Poisson process.

## Training, evaluation, and artifacts

The loader accepts the public archive's daily CSVs under `data/azure/`. The
combined Feather archive supplied with this checkout can be converted directly
to that layout:

```bash
python -m experiments.convert_azure_feather C:\path\to\archive.zip
```

The converter streams the `day`-tagged Feather tables into 14 invocation and
14 duration CSVs, validates the required columns and day coverage, and does not
retain Feather source files or commit any dataset content. Then run:

```bash
python -m experiments.train_forecasters
python -m experiments.eval_forecasters
```

Training streams the daily CSV rows for the selected functions and writes
design matrices in bounded chunks to temporary disk-backed NumPy arrays.
Scikit-learn fits against those memory maps instead of retaining a Python list
of all feature rows. The estimator still needs working memory while fitting.
`--chunk-rows` controls feature-generation chunk size.

Trained estimators and `metadata.json` are written under
`models/artifacts/real_trace/`. Metadata records the selected function groups, day
boundaries, canonical selected-data SHA-256, feature/model configuration,
validation metrics, and library versions. Wall-clock training time is not
stored so that metadata can be reproduced from the same data and environment.
Evaluation rejects stale models if the selected data hash or function manifest
differs.

Outputs:

- `models/results/forecast_validation_real.csv`
- `models/results/forecast_feature_importance_real.csv`
- `models/results/forecast_eval_real.csv` (validation and final-test rows)

Evaluation rows include both an `overall` scope and a `stratum` scope, so
forecast errors can be compared for the workload classes in the committed
selection manifest rather than relying only on a pooled score.

The pre-existing `models/results/forecast_eval.csv` is from the earlier synthetic
seed-based experiment. It is not evidence for a real-trace verdict and is not
overwritten by these commands.

## Verdict

On the committed 20-function manifest's held-out test split (days 12-14,
four disjoint test functions; one per stratum), full HGB **does not beat EWMA
overall**: MAE is 71.474294 versus 2.665898 requests/second. Both methods have
effectively zero MAE for the selected bursty/sparse function, and HGB beats
EWMA on the selected diurnal function (0.000069 versus 0.000139). It loses on
the selected high-volume function (285.882276 versus 10.663182) and steady function
(0.014830 versus 0.000272). These per-stratum results are based on one held-out
function each and should not be read as population-level evidence.

The pooled burst MAE is 35.328757 for HGB versus 1.701886 for EWMA, and pooled
MAE/noise-floor is 130.297 versus 4.860. HGB q90 coverage is 0.966 (flagged
miscalibrated, over-covering), compared with EWMA's 0.899. The full values and
per-stratum rows are in [`models/results/forecast_eval_real.csv`](../models/results/forecast_eval_real.csv);
these results show a narrow diurnal win but do not support an overall ML
advantage on this small, stratified test sample.
