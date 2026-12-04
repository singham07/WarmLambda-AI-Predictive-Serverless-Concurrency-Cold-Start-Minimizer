# Results and validation findings

All figures below are outputs of the simulator, not production measurements.
Costs are dimensionless model units. They are not cloud-provider prices.

## Synthetic benchmark

Across the six registered synthetic scenarios, the oracle produced zero cold
starts and therefore had the fewest cold starts in every scenario. This is an
unattainable lower bound: it sees future arrivals and assumes ideal
instantaneous provisioning.

The five-seed baseline and forecast-policy runs show that WarmLambda improves
on no warming in several cases, but does not dominate the alternatives:

| Scenario | Policy | Cold-start rate | Cost units | Comparison |
|---|---|---:|---:|---|
| moderate | no warming | 0.003563 | 15,722.0 | Reference |
| moderate | `wl_full` | 0.003231 | 15,857.6 | Fewer cold starts, about 0.9% more cost |
| high load | no warming | 0.000869 | 58,545.6 | Reference |
| high load | `wl_full` | 0.000571 | 60,910.3 | Fewer cold starts, about 4.0% more cost |
| high load | fixed 10 | 0.000583 | 60,363.6 | Slightly more cold starts at lower cost |
| scheduled bursts | no warming | 0.008316 | 13,997.0 | Reference |
| scheduled bursts | `wl_full` | 0.007889 | 14,281.1 | Modest improvement, about 2.0% more cost |
| scheduled bursts | fixed 5 | 0.003528 | 20,742.6 | Far fewer cold starts, about 48% more cost |
| daily cycle | no warming | 0.001733 | 23,433.6 | Reference |
| daily cycle | `wl_full` | 0.001438 | 23,941.0 | Fewer cold starts, about 2.2% more cost |

These are descriptive means, not claims of statistically significant wins.
The benchmark-v2 sensitivity sweep and paired confidence-interval reports were
not completed in this run; no `summary_v2.md` or benchmark-v2 CSV was produced.

## Azure Functions Trace 2019

The forecasting test used days 12-14 and four held-out functions, one per
stratum. The ML model loses substantially overall to EWMA:

| Forecaster | Test MAE (requests/second) | Burst-window MAE | q90 coverage |
|---|---:|---:|---:|
| EWMA | 2.665898 | 1.701886 | 0.899 |
| Histogram gradient boosting | 71.474294 | 35.328757 | 0.966 (miscalibrated) |

HGB's only stratum-level win is on the one selected diurnal function (MAE
0.000069 versus EWMA's 0.000139). It loses on the selected high-volume
function (285.882276 versus 10.663182) and steady function (0.014830 versus
0.000272). The bursty/sparse function has effectively zero point-forecast
error for both. These single-function strata are not population-level evidence.

The scale-to-zero simulation also exposes a policy tradeoff:

| Scenario | Policy | Mean burst cold starts | Mean cost units | Burst p99 (s) |
|---|---|---:|---:|---:|
| scheduled bursts | no warming | 58.85 | 9,817.9 | 1.1048 |
| scheduled bursts | `wl_full_seasonal` | 45.10 | 10,222.0 | 0.9144 |
| scheduled bursts | fixed 10 | 0.40 | 36,032.2 | 0.5626 |
| daily cycle | no warming | 181.65 | 19,050.3 | 0.6731 |
| daily cycle | `wl_full_seasonal` | 97.35 | 20,006.8 | 0.6106 |
| daily cycle | fixed 10 | 24.80 | 38,880.3 | 0.5763 |

`wl_full_seasonal` reduces burst cold starts relative to no warming, at modestly
higher cost, but loses to fixed-10 warming on burst cold starts and burst p99.
Fixed-10 achieves that quality at substantially higher cost. The oracle again
has zero cold starts and is not deployable.

## Reproduction status and limitations

The real-trace selection, training, evaluation, synthetic experiments, and
scale-to-zero experiments completed. The full
`python -m experiments.run_all` reproduction reached benchmark-v2, but that
five-seed sweep across the selected real functions and all sensitivity cases
was stopped after extended runtime. Consequently, the benchmark-v2 CSV, its
paired confidence-interval summary, and Pareto figures remain unverified and
are not included as findings here.

The measurements depend on simulated lifecycle, execution-time, and cost
assumptions. Azure input is minute-binned, hiding sub-minute bursts; the
selected function sample and held-out strata are small. No production,
provider-price, or live AWS/Azure validation was performed.

Source outputs: [synthetic policy metrics](../results/final_metrics.csv),
[scale-to-zero summary](../results/realistic_summary.md), and
[real-trace forecast evaluation](../models/results/forecast_eval_real.csv).
