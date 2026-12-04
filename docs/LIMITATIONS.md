# WarmLambda AI: Simulator Limitations and Non-Claims

This document outlines the architectural simplifications of the WarmLambda AI simulator compared to production cloud environments, identifies unmodelled phenomena, and clearly defines the non-claims of this project.

---

## 1. Simplifications Versus Real AWS Lambda

While the simulator takes inspiration from AWS Lambda container lifecycles, it intentionally simplifies platform mechanics for clear mathematical evaluation:

1. **Single Invocation Concurrency Model**:
   - The simulator assumes one invocation per instance (`concurrency_per_instance = 1`). While this reflects standard AWS Lambda behavior, commercial platforms use sophisticated internal multiplexing and container pooling heuristics.
2. **Fixed Cold Start Initialization Latency**:
   - In the simulator, cold start latency is a constant value (`init_time_s = 1.0` seconds by default). In real AWS Lambda, cold start duration varies significantly based on deployment package size, programming language runtime (e.g. JVM vs Go/Node), container image layers, and VPC Elastic Network Interface (ENI) attachment delays.
3. **Absence of SnapStart and Snapshot Caching**:
   - Real-world serverless platforms deploy optimizations such as AWS Lambda SnapStart, which restores initialized microVM snapshots in tens of milliseconds rather than executing full cold boots. The simulator models traditional cold starts without microVM snapshotting.
4. **Instantaneous Centralized Dispatch and Routing**:
   - All invocations are scheduled via a centralized, instantaneous discrete-event queue with zero platform overhead. In reality, serverless architectures rely on distributed load balancers, front-end routers, and placement services across multiple availability zones, introducing scheduling jitter and network transit latency.
5. **Log-Normal Execution Time Assumption**:
   - Execution times in the simulator follow a unimodal log-normal distribution. Real-world serverless execution durations are often multimodal, displaying distinct clusters corresponding to database connection pool hits, cache misses, network timeouts, or payload size variations.
6. **Abstract Cost Modeling**:
   - The simulator applies uniform dimensionless weights (`warm_cost_weight = 1.0`, `busy_cost_weight = 1.0`) per instance-second. Commercial cloud billing involves millisecond-granularity metering, memory allocation tiers (128 MB to 10 GB), per-request charges ($0.20 per 1M requests), Provisioned Concurrency pricing tiers, and egress data transfer costs.
7. **Minute-Resolution Public Traces**:
   - The Azure Functions Trace 2019 invocation counts are aggregated by minute. Expanding each minute's total with uniform arrival times is a deterministic-seed approximation, not an observed within-minute arrival pattern. Minute resolution hides sub-minute bursts and can understate synchronized arrivals, queueing, and cold-start pressure. Duration percentiles in the dataset describe weighted 30-second averages rather than individual invocations, so the inferred execution-time spread is approximate.
8. **Benchmark v2 Real-Trace Window**:
   - To keep high-volume real workloads tractable, benchmark v2 uses only the first active one-minute slice for each selected function, not a full-day trace. Its one-factor-at-a-time sensitivity sweep does not measure interactions among decision interval, epsilon, headroom, and cost weight. The AWS-like (ASSUMED) option is a dimensionless relative-cost model, not an AWS billing estimate.
9. **Causal Baseline Approximations**:
   - `target_tracking` reacts at discrete decision ticks and estimates demand from busy instances plus queued requests converted to instance demand; it does not model AWS Application Auto Scaling's exact metrics, alarms, or cooldown timing.
   - `scheduled` learns only from previous simulated days and has no profile for a given hour on the first day.
   - `hybrid_histogram` infers idle gaps from non-empty decision windows, so its intervals are quantized and can hide multiple invocations within a window. It uses a simplified modal-gap rule and fixed keep-alive duration rather than the paper's full histogram parameterization, pattern-change detection, and ARIMA forecasting. It is an educational causal baseline, not a replication of the published policy.
10. **Benchmark-v2 Statistical Power**:
   - Confidence intervals resample independent seed clusters for synthetic scenarios and function clusters for Azure traces. Repeated runs of one function or seed are not independent samples. The default five real functions per stratum and five synthetic seeds provide limited cluster counts, so intervals may be wide and cannot support strong population-level claims. The bootstrap quantifies variability across those sampled clusters; it does not account for model misspecification, trace selection bias, or uncertainty in the simulator assumptions.
   - Gap-closed values are undefined when no-warming and oracle have equal cold-start counts or p99 latency. Such pairs are excluded from that metric's interval, and sparse valid pairs can make the comparison unavailable. Pareto error bars are marginal 95% intervals, not a joint confidence region or a statistical test of Pareto dominance.
11. **Reproduction Scope**:
   - `python -m experiments.run_all` fixes experiment order and seeds, but real-trace outputs are reproducible only with the same local dataset files, selected-function manifest rules, and compatible dependency versions. The dataset is intentionally not committed.
   - Benchmark-v2 evaluates independent seeds in parallel (up to four workers by default) and writes completed-seed checkpoints to `results/benchmark_v2.partial.csv`. A later run starts over rather than resuming from that partial file.
   - The bootstrap intervals describe the sampled functions and seeds; they do not establish population-wide or production performance. Oracle is a simulator-only lower bound on cold starts under the tested model, not an achievable policy or a proof about cloud platforms.

---

## 2. Unmodelled Phenomena

The following physical and operational factors are not simulated:

- **Hardware Heterogeneity**: Differing CPU generations, memory bus architectures, and noisy-neighbor contention across shared physical servers.
- **Garbage Collection (GC) Pauses**: Java or Node.js runtime garbage collection cycles that cause transient latency spikes in warm containers.
- **Memory Exhaustion (OOM) and Restarts**: Instances terminating due to memory leaks or exceeding provisioned memory boundaries.
- **Worker Node Failure and Eviction**: Physical host reboots, maintenance evictions, or hypervisor rescheduling events.
- **Concurrency Burst Limits**: AWS Lambda imposes account-level regional burst limits (e.g. 500 to 3,000 instances/minute depending on region). The simulator only enforces a global `max_instances` ceiling.
- **Firecracker MicroVM Internals**: Kernel initialization, jailer confinement, and virtio device emulation delays.

---

## 3. Explicit Non-Claims

To maintain academic and scientific integrity, this project explicitly states:

1. **No Superiority Claim Over Commercial Systems**:
   - We do not claim that WarmLambda or any implemented algorithm is superior to AWS Lambda, Google Cloud Functions, or Azure Functions in production environments. Commercial systems employ complex proprietary fleet-wide telemetry across millions of concurrent users.
2. **No Real-World Dollar Savings**:
   - The cost values reported by the simulator are dimensionless resource units designed for controlled comparative experiments. They do not correlate directly with specific dollar amounts or guarantee financial savings on real AWS bills.
3. **No General Workload Universality**:
   - The six synthetic scenarios represent specific idealized stress tests. Real enterprise serverless workloads exhibit diverse patterns that may not align with these mathematical generators.
   - The seasonal period is given to the forecaster as a known cycle.
   - Results on synthetic traffic do not prove real-world gains.
   - The 60 s idle timeout in the old benchmark makes its no-warming baseline easy to keep warm.
4. **No Affiliation with Amazon Web Services**:
   - WarmLambda AI is an independent academic research and education project at GLA University. It is not affiliated with, sponsored by, or endorsed by Amazon Web Services (AWS) or Amazon.com, Inc.
