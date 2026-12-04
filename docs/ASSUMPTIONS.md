# WarmLambda AI: Simulation Assumptions

This document enumerates the core modeling assumptions, parameter values, and design rationale of the WarmLambda AI simulator.

> [!NOTE]
> All simulation outputs, instance counts, and cost metrics are simulated mathematical estimates under stated theoretical assumptions. They are not real AWS Lambda measurements, telemetry, or AWS billing invoices.

---

## 1. Summary of Simulation Parameters

The table below maps all configurable simulation parameters from `SimConfig` ([backend/warmlambda/core/config.py](../backend/warmlambda/core/config.py)) to their default values, units, and engineering rationales.

| Parameter | Default Value | Units | Rationale |
|---|---|---|---|
| `duration_s` | `3600.0` | seconds | Standard 1-hour simulation window. Sufficient to capture multiple cycles of periodic traffic and observe warm instance expiration dynamics. |
| `init_time_s` | `1.0` | seconds | Cold start initialization penalty. Models container creation, language runtime boot, and dependency initialization before invocation handling begins. |
| `mean_exec_s` | `0.2` | seconds | Mean invocation execution duration (log-normal parameter mu). Typical of I/O-bound microservices or lightweight API handlers (200 ms). |
| `exec_sigma` | `0.5` | seconds | Standard deviation of invocation execution duration (log-normal parameter sigma). Captures variance and right-skewed latency tails in web requests. |
| `idle_timeout_s` | `60.0` | seconds | Inactivity duration before an idle warm container is evicted. A long timeout can make `no_warming` behave like keep-warm by retaining on-demand instances. |
| `max_instances` | `100` | instances | Platform-level concurrency ceiling. Prevents unbounded instance allocation and simulates resource limits or account concurrency quotas. |
| `concurrency_per_instance` | `1` | invocations | Invocations handled concurrently per instance container. Matches standard AWS Lambda container concurrency semantics (single request per worker). |
| `queue_timeout_s` | `10.0` | seconds | Maximum queue dwell time before invocation drop. Represents API Gateway or client request timeout thresholds (HTTP 504 / 429 throttle error). |
| `decision_interval_s` | `20.0` | seconds | Policy evaluation tick period. Defaults to 20; the dashboard offers 1, 5, 10, and 20 second presets, and the API accepts any positive value. |
| `lead_time_s` | `21.0` | seconds | Derived provisioning horizon: `init_time_s + decision_interval_s`. |
| `warm_cost_weight` | `1.0` | unit / instance-second | Dimensionless resource consumption multiplier for an instance held idle in the warm state. |
| `busy_cost_weight` | `1.0` | unit / instance-second | Dimensionless resource consumption multiplier for an instance actively executing invocations. Baseline reference cost. |

---

## 2. Traffic Scenario Assumptions

All traffic traces are generated using a non-homogeneous Poisson process (NHPP) via Lewis-Shedler thinning ([backend/warmlambda/core/traffic.py](../backend/warmlambda/core/traffic.py)).

| Scenario | Rate Function Formula | Peak Rate | Total Expected Invocations | Workload Characteristics |
|---|---|---|---|---|
| `moderate` | `3.0 * (1.0 + 0.30 * sin(2*pi*t / 1200))` | 3.90 req/s | 10,800 req / hour | Gentle diurnal-style oscillation (+-30% sinusoidal wave with 20-minute cycle). Tests baseline tracking. |
| `high_load` | `30.0 * (0.6 + 0.8 * (t / 3600))` | 42.0 req/s | 108,000 req / hour | Sustained heavy traffic with linear ramp (0.6x at start to 1.4x at end). Tests scaling under sustained saturation. |
| `extreme` | `2.0 req/s` base + 3 to 6 spikes of `15x` (`30.0 req/s`) | 30.0 req/s | ~13,000 to 20,000 req / hour | Low background traffic interrupted by unannounced, massive bursts lasting 30 to 120 seconds each. Tests reactive and forecast resilience. |
| `periodic` | `5.0 * (1.0 + 0.60 * sin(2*pi*t / 600))` | 8.0 req/s | 18,000 req / hour | High-amplitude oscillation (+-60% sinusoidal wave with 10-minute cycle). Completes 6 full cycles per hour. Tests seasonal naive forecasters. |

---

The realistic experiment adds `scheduled_bursts` and `daily_cycle`. It uses
`idle_timeout_s=10.0` to model a scale-to-zero platform. Its seasonal
forecaster is given the known cycle as a stated assumption: 600 seconds for
`scheduled_bursts` and 1800 seconds for `daily_cycle`.

## 2.1 Azure Functions Trace 2019

The optional real-workload loader in
[`backend/warmlambda/core/real_traces.py`](../backend/warmlambda/core/real_traces.py)
reads the public Azure Functions Trace 2019 archive from
[Azure/AzurePublicDataset](https://github.com/Azure/AzurePublicDataset). Its
invocation files are `invocations_per_function_md.anon.d01.csv` through
`d14.csv`; each row has `HashOwner`, `HashApp`, `HashFunction`, `Trigger`,
then minute-count columns `1` through `1440`. Function identity is the
three-field tuple `(HashOwner, HashApp, HashFunction)`. The paired
`function_durations_percentiles.anon.dNN.csv` files provide `Average` in
milliseconds and weighted percentiles of 30-second execution-time averages.

Each minute's recorded count is preserved and expanded into independent,
uniformly distributed arrival times within that minute. A fixed seed makes
the placement reproducible. The per-day `Average` duration is converted from
milliseconds to seconds; when available, the 25th/75th percentile range is
used to approximate the lognormal spread. Missing duration data uses a
lognormal distribution with mean `0.2 s` and sigma `0.5`. Install the
CC-BY-licensed dataset locally under `data/azure/` (download link and missing
data diagnostic are provided by the loader); it is intentionally not tracked.
For example, `generate_trace(("owner-hash", "app-hash", "function-hash"),
(1, 3), seed=42)` returns `list[Request]` for days 1 through 3, with each
day starting 86,400 simulated seconds after the previous day.

To select and record a reproducible sample of five functions from each
workload stratum, run `python -m experiments.select_functions`. Its committed
manifest, [`models/training/selected_functions.json`](../models/training/selected_functions.json),
records the selected hashed IDs and metrics. The criteria are low minute-count
coefficient of variation for steady functions, high lag-one-day autocorrelation
of hourly totals for diurnal functions, high variation or low mean rate for
bursty/sparse functions, and top-decile mean rate for high-volume functions.
The selection uses the full 14-day trace; correlations use matching hourly
totals on adjacent days.

## 2.2 Benchmark v2

`python -m experiments.run_benchmark_v2` evaluates every synthetic scenario
and one first-active-minute slice from each committed Azure function stratum.
The real dataset must be installed locally under `data/azure/`. The sweep
crosses all requested `init_time_s` and `idle_timeout_s` values, then varies
decision interval, epsilon, headroom, and warm cost weight one factor at a
time around the documented reference configuration. Outputs are
`results/benchmark_v2.csv` and `results/benchmark_v2_outcomes.png`.

The CSV compares `wl_full` and `wl_quantile_full` against the best of
No-Warming, Fixed-5, Reactive, Target Tracking, Scheduled, and Hybrid
Histogram separately for each reported metric. The scheduled policy has no
prior-day profile in these one-hour/one-minute benchmark workloads and
therefore remains at zero target; evaluate it with a multi-day trace to assess
its learned schedule. Values
within 1% relative difference count as ties; p50/p95/p99 latency, cold-start
rate, burst cold starts, SLO violation rate, drop rate, and cost are lower-is-
better, while utilization is higher-is-better. Use `--synthetic-only` if the
public traces are unavailable. The default cost mode retains the simulator's
dimensionless cost. `--cost-mode aws-like-assumed` instead labels cost as
**AWS-like (ASSUMED)** and computes busy seconds at weight 1, idle warm seconds
at the selected idle-to-busy ratio (0.25, 0.5, or 1.0), and initialization
seconds at weight 1. This is a relative model only and never represents
provider prices or dollars.

The runner also writes `results/summary_v2.md` and two Pareto figures. The
summary includes paired confidence intervals for every unordered policy pair
at the reference configuration, including each synthetic scenario and Azure
workload group. Gap closed is normalized against no-warming and the oracle
for every policy; a zero denominator is reported as undefined rather than
replaced with a number. `python -m experiments.run_all` runs the documented
experiment pipeline in a fixed order with fixed seeds. It requires the local
Azure dataset by default; `--synthetic-only` explicitly omits trace selection,
forecaster training/evaluation, and real-trace benchmark workloads.

The headline gap-closed metric is
`(no_warming - policy) / (no_warming - oracle)` and is computed per paired
workload/seed for both cold-start counts and p99 latency. An equal no-warming
and oracle value makes the denominator zero; that observation is marked
undefined and omitted from that metric's confidence interval. The summary
includes every unordered policy pair, reports the pairwise cost ratio, and
reports cold starts avoided per extra total instance-second relative to
no-warming. Its 95% intervals use at least 10,000 paired cluster-bootstrap
resamples: synthetic runs are clustered by seed and real traces by function
ID. Wins and losses are claimed only when the interval for the
policy-minus-comparator gap-closed difference excludes zero; otherwise the
wording is “no significant difference.” The Pareto figures show mean cost against cold-start rate and
p99 latency at the reference warm-cost weight, with cluster-bootstrap 95%
error bars. These intervals describe variation among the sampled seeds or
functions, not uncertainty in the simulator's assumptions.

## 3. Policy Assumptions and Capacity Quantiles

The additional baselines are causal and use only completed traffic windows
and/or the current simulator state:

- **`target_tracking`** sizes the pool as
  `ceil((busy_instances + ceil(queue / concurrency_per_instance)) / target_utilization)`,
  with a default utilization target of 0.7, bounded scale steps, and
  scale-out/scale-in cooldown windows. Scale-out is allowed during cooldown;
  cooldowns delay reductions.
- **`scheduled`** averages each hour's completed arrival windows across
  strictly prior simulated days. It converts the mean rate to concurrency
  with Little's Law and the configured headroom. It has no same-day profile
  for its first occurrence of an hour, so returns zero until a prior day is
  available.
- **`hybrid_histogram`** approximates invocations as occurring at the
  midpoint of each non-empty completed decision window, builds a range-limited
  histogram of gaps between active windows, and uses the modal bucket's
  median gap as the next-arrival estimate. It requests capacity from
  `init_time_s + decision_interval_s` before that estimate, then retains it
  through a fixed keep-alive window. Until enough in-range gaps are observed,
  it uses a fixed keep-alive window after the latest active window.

The histogram baseline is inspired by the keep-alive and pre-warming
components in Shahrad et al., “Serverless in the Wild: Characterizing and
Optimizing the Serverless Workload at a Large Cloud Provider,” USENIX ATC
2020 ([paper](https://www.usenix.org/system/files/atc20-shahrad.pdf)). It is
not a reproduction: window midpoints replace invocation timestamps, a modal
gap replaces the paper's histogram head/tail parameterization, and it omits
the paper's pattern-change detection and time-series forecasting component.

The `wl_littles_law` baseline uses Little's Law from queueing theory:

$$L = \lambda \cdot W$$

Where:
- $L$ is the required concurrency (average active instances).
- $\lambda$ is the forecasted arrival rate (requests per second) predicted for the upcoming window.
- $W$ is the mean service time (`mean_exec_s`).

The quantile policies model concurrent demand as Poisson with mean
`forecast_rate * min(mean_exec_s, lead_time_s)`, and choose the smallest
integer capacity `N` such that the probability of demand exceeding `N` is at
most the configured epsilon (default 0.05):

$$P(X > N) \leq \epsilon,\quad X \sim \text{Poisson}(\lambda \cdot \min(W,L))$$

- **Lead time**: `L` is `init_time_s + decision_interval_s`, the horizon during which capacity changes become available.
- **Epsilon**: Maximum tolerated Poisson tail probability (default 0.05).
- **Warm Budget**: Optional upper bound on proactively maintained warm containers to prevent cost overruns.
- **Reactive Correction**: Hybrid quantile mode takes the maximum of quantile forecast capacity and current busy + queued load.
- **Oracle**: Uses the actual request arrival and execution times to provision the next interval's peak concurrency immediately. It cheats and is only an unattainable upper bound.

---

## 4. Cost Model Assumptions

1. **Dimensionless Units**: Costs are computed as total instance-seconds weighted by state:
   $$\text{Total Cost} = (\text{busy\_seconds} \cdot \text{busy\_cost\_weight}) + ((\text{idle\_warm\_seconds} + \text{init\_seconds}) \cdot \text{warm\_cost\_weight})$$
2. **Billing Equivalence**: We assume maintaining an idle warm container incurs resource cost comparable to an active container (`warm_cost_weight = 1.0`). In platforms with discounted provisioned pricing, `warm_cost_weight` can be adjusted downward (e.g. 0.25 to 0.50).
3. **No Financial Claims**: The calculated cost is an internal relative metric to evaluate cost-performance trade-offs across policies under equal assumptions. It does not map to dollar pricing on any public cloud.
