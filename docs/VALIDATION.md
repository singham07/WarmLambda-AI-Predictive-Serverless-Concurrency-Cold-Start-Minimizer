# WarmLambda AI: Test Validation and Correctness Suite

This document describes the validation methodology, deterministic testing principles, and automated test cases that ensure simulator correctness.

All 277 test cases in the test suite run with:

```bash
pytest
```

---

## 1. Hand-Computed Ground-Truth Verification

To ensure that the discrete-event simulation engine behaves exactly according to queueing theory, hand-computed scenarios with analytically determined latencies are verified In [tests/test_simulator.py](../tests/test_simulator.py):

### Case 1: Single Request Cold Start
- **Input**: One request arriving at $t = 0.0$ s with execution duration $0.5$ s and `init_time_s = 1.0` s.
- **Expected Outcome**: Cold start triggered (`cold = True`), dispatch at $t = 1.0$ s, completion at $t = 1.5$ s.
- **Assertion**:
  $$\text{Latency} = \text{init\_time\_s} + \text{exec\_s} = 1.0 + 0.5 = 1.5\text{ s}$$
- **Result**: Matches hand calculation within $10^{-9}$ numerical tolerance.

### Case 2: Warm Instance Reuse
- **Input**: Two sequential requests: Request 0 at $t = 0.0$ s (exec 0.5 s) and Request 1 at $t = 10.0$ s (exec 0.5 s), with `idle_timeout_s = 300.0` s.
- **Expected Outcome**:
  - Request 0 cold starts, completing at $t = 1.5$ s, leaving the instance idle and warm.
  - At $t = 10.0$ s ($8.5$ s after Request 0 completed, well within the 300 s window), Request 1 immediately reuses the warm instance without cold start delay.
- **Assertion**:
  $$\text{Latency}_0 = 1.5\text{ s (cold)},\quad \text{Latency}_1 = 0.5\text{ s (warm)},\quad \text{cold}_1 = \text{False}$$
- **Result**: Validated.

### Case 3: Overlapping Requests with Concurrency Limit 1
- **Input**: Two overlapping requests: Request 0 at $t = 0.0$ s (exec 2.0 s) and Request 1 at $t = 0.1$ s (exec 0.5 s), with `concurrency_per_instance = 1`.
- **Expected Outcome**: When Request 1 arrives at $t = 0.1$ s, Instance 0 is busy initializing/executing. The simulator must provision a second independent instance.
- **Assertion**: Both requests experience cold starts (`cold = True`), verifying that instance concurrency limits are enforced.

### Case 4: Zero Cold Start Initialization Penalty
- **Input**: `init_time_s = 0.0` s with single request (exec 0.5 s).
- **Expected Outcome**: Even though the instance is fresh, initialization latency is 0.0 s.
- **Assertion**: $\text{Latency} = \text{exec\_s} = 0.5$ s.

### Case 5: Queue Dwell Timeout and Dropped Invocations
- **Input**: `max_instances = 1`, `queue_timeout_s = 0.2` s, Request 0 at $t = 0.0$ s (exec 5.0 s), and Request 1 at $t = 0.5$ s (exec 0.5 s).
- **Expected Outcome**: Request 0 occupies the only available instance until $t = 6.0$ s. Request 1 waits in the queue until $t = 0.5 + 0.2 = 0.7$ s, at which point it times out.
- **Assertion**: Request 1 is flagged as `dropped = True` with `latency_s = None`.

---

## 2. Conservation of Requests and Resources

In [tests/test_simulator.py](../tests/test_simulator.py), the simulator enforces strict physical conservation laws:

1. **Request Conservation**:
   For any trace of $N$ input requests:
   $$N_{\text{completed}} + N_{\text{dropped}} = N_{\text{total}}$$
   Every input request ID appears in the output records exactly once, with zero missing or duplicate invocations.
2. **Instance-Seconds Conservation**:
   - Aggregate instance time is tracked across three mutually exclusive states:
     $$\text{busy\_seconds} \ge 0,\quad \text{idle\_warm\_seconds} \ge 0,\quad \text{init\_seconds} \ge 0$$
   - Total busy seconds is guaranteed to be greater than or equal to the sum of actual execution durations of all completed invocations:
     $$\text{busy\_seconds} \ge \sum_{i \in \text{completed}} (\text{finish}_i - \text{start}_i)$$

---

## 3. Monotonicity of Fixed Warming

In [tests/test_policies.py](../tests/test_policies.py) (`TestFixedMonotonicity`):

- **Hypothesis**: For a given fixed traffic trace, systematically increasing the number of pre-warmed instances ($n \in \{0, 1, 2, 5, 10, 20\}$) must not increase the overall cold start count.
- **Verification**: The test executes `FixedWarming(n)` on identical traces generated under the `moderate` scenario. The cold start count monotonically decreases as $n$ increases:
  $$\text{ColdStarts}(n=0) \ge \text{ColdStarts}(n=1) \ge \dots \ge \text{ColdStarts}(n=20)$$
- **Boundary Handling**: The test framework documents and inspects discrete-event race conditions where premature instance expiration during rapid arrival shifts can create rare non-monotonicities.

---

## 4. Strict Proof of No Future Data Leakage

In [tests/test_no_future_leak.py](../tests/test_no_future_leak.py), causal
perturbation tests keep the prefix unchanged, alter only later arrivals, and
compare policy decisions through the cutoff. Coverage includes the predictive
WarmLambda variants, target tracking, and hybrid histogram; a multi-day
schedule test confirms `scheduled` uses the completed prior-day profile.

The oracle check in [tests/test_policies.py](../tests/test_policies.py) compares
its cold-start count to every causal policy for each of the six registered
synthetic scenarios. The tested oracle uses future arrivals and assumes ideal
instant provisioning; it is deliberately not included in the causal checks.

---

## 5. Statistical, Data, Registry, and API Checks

- **Poisson capacity sizing**: [tests/test_capacity_plan.py](../tests/test_capacity_plan.py)
  checks known quantiles at several Poisson means and verifies both the
  overflow bound and the minimal-capacity condition.
- **Azure fixture loading**: [tests/test_real_traces.py](../tests/test_real_traces.py)
  validates the real column schema, seeded minute expansion, duration
  statistics, missing-duration behavior, and clear missing-data diagnostics
  using temporary synthetic CSV fixtures.
- **Bootstrap sanity**: [tests/test_stats.py](../tests/test_stats.py) verifies
  exact confidence intervals for constant paired differences, cluster
  resampling, invalid-pair handling, and the 10,000-resample minimum.
- **Registry and API model failures**:
  [tests/test_ml_forecasting.py](../tests/test_ml_forecasting.py) verifies a
  missing model artifact raises an explicit error. API tests verify that
  unknown model names fail schema validation, missing artifacts return HTTP
  503 with training instructions, and responses identify the active forecaster.
- **API response contracts**: [tests/test_api.py](../tests/test_api.py) exercises
  request validation, response schemas, policy routes, real-trace errors, and
  benchmark confidence-interval payloads.

---

## 6. Determinism and Reproducibility by Seed

In [tests/test_traffic.py](../tests/test_traffic.py):

1. **Seed Invariance**:
   For any scenario and configuration, executing `generate_trace(scenario, cfg, seed)` with the same integer seed produces identical request counts, timestamps, and execution durations:
   $$\text{Trace}(s, \text{cfg}, \text{seed}_A) \equiv \text{Trace}(s, \text{cfg}, \text{seed}_A)$$
2. **Seed Entropy**:
   Traces generated with different seeds (`seed=1` vs `seed=2`) produce distinct Poisson arrival sequences, satisfying statistical divergence checks.
3. **Trace Round-Trip Integrity**:
   Saving a generated trace to CSV via `save_trace` and reloading it via `load_trace` produces identical `Request` objects with zero numerical drift.
