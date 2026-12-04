"""
api.services
============
Simulation execution, policy orchestration, interval downsampling,
and summary aggregation services for the WarmLambda AI API.
"""

from __future__ import annotations

import csv
import importlib.util
import logging
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import HTTPException
from scipy.stats import poisson

from backend.api.schemas import (
    CapacityPlanPoint,
    CompareRequest,
    IntervalPoint,
    RealTraceRunRequest,
    RunRequest,
)
from backend.warmlambda.core.capacity import capacity_from_quantile, capacity_from_rate
from backend.warmlambda.core.config import SimConfig
from backend.warmlambda.core.forecaster_registry import (
    MODEL_DIR,
    default_model_name,
    get_forecaster,
)
from backend.warmlambda.core.metrics import compute_metrics
from backend.warmlambda.core.policies.base import Policy, SimState, TrafficHistory
from backend.warmlambda.core.policies.fixed import FixedWarming
from backend.warmlambda.core.policies.hybrid_histogram import HybridHistogram
from backend.warmlambda.core.policies.no_warming import NoWarming
from backend.warmlambda.core.policies.oracle import Oracle
from backend.warmlambda.core.policies.reactive import Reactive
from backend.warmlambda.core.policies.scheduled import Scheduled
from backend.warmlambda.core.policies.target_tracking import TargetTracking
from backend.warmlambda.core.real_traces import (
    DEFAULT_DATA_DIR,
    DEFAULT_MEAN_EXEC_S,
    discover_duration_files,
    generate_trace as generate_real_trace,
    load_duration_stats,
)
from backend.warmlambda.core.simulator import IntervalRecord, SimResult, simulate
from backend.warmlambda.core.traffic import Request, generate_trace


logger = logging.getLogger("warmlambda.api.services")
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
_RESULTS_SUMMARY_CSV = _PROJECT_ROOT / "results" / "final_metrics.csv"
BENCHMARK_V2_CSV = _PROJECT_ROOT / "results" / "benchmark_v2.csv"


def collect_runtime_checks() -> dict[str, bool]:
    """Return lightweight readiness checks for health and startup diagnostics."""
    default_name = default_model_name()
    default_model_path = MODEL_DIR / f"{default_name}.joblib"
    gru_path = MODEL_DIR / "gru.keras"
    has_tf = importlib.util.find_spec("tensorflow") is not None
    has_azure_data = (
        DEFAULT_DATA_DIR.is_dir()
        and any(DEFAULT_DATA_DIR.glob("invocations_per_function_md.anon.d*.csv"))
    )
    return {
        "static_ui": _STATIC_INDEX.is_file(),
        "default_model": default_model_path.is_file(),
        "hgb_model": (MODEL_DIR / "hgb.joblib").is_file(),
        "gru_available": has_tf and gru_path.is_file(),
        "results_summary": _RESULTS_SUMMARY_CSV.is_file(),
        "benchmark_summary": BENCHMARK_V2_CSV.is_file(),
        "azure_trace_data": has_azure_data,
    }


class WarmLambdaHybridPolicy(Policy):
    """Proactive and/or reactive WarmLambda policy variant.

    Supports:
    - 'wl_forecast_only': Little's Law on EWMA arrival rate forecast.
    - 'wl_correction_only': Headroom applied reactively to current busy+queue load.
    - 'wl_full': Max of proactive forecast capacity and reactive concurrency load.
    - 'wl_littles_law': Explicit Little's Law forecast-only baseline.
    - 'wl_quantile_forecast_only' / 'wl_quantile_full': Poisson-quantile sizing.
    """

    def __init__(
        self,
        mode: str,
        cfg: SimConfig,
        headroom: float = 0.5,
        model: str = "ewma",
        epsilon: float = 0.05,
        seasonal_period_s: Optional[float] = None,
    ) -> None:
        self.mode = mode
        self.cfg = cfg
        self.headroom = float(headroom)
        self.epsilon = float(epsilon)
        self.name = mode
        period_windows = (
            max(1, round(seasonal_period_s / cfg.decision_interval_s))
            if seasonal_period_s is not None else 60
        )
        self.forecaster = get_forecaster(model, period_windows)
        self.last_forecast_rate: Optional[float] = None
        self.forecast_history: dict[float, float] = {}

    def decide(self, history: TrafficHistory, state: SimState) -> int:
        proactive_modes = {
            "wl_forecast_only",
            "wl_full",
            "wl_littles_law",
            "wl_quantile_forecast_only",
            "wl_quantile_full",
        }
        if not history.counts and self.mode in proactive_modes:
            return max(0, min(self.cfg.max_instances, 1))

        rate = self.forecaster.predict(history.counts, history.window_s)
        self.last_forecast_rate = rate
        self.forecast_history[history.now] = rate

        if self.mode in {"wl_forecast_only", "wl_littles_law"}:
            target = capacity_from_rate(
                rate=rate,
                mean_exec_s=self.cfg.mean_exec_s,
                headroom=self.headroom,
                max_instances=self.cfg.max_instances,
            )
        elif self.mode == "wl_correction_only":
            curr_load = state.busy_instances + state.queue_length
            target = math.ceil(curr_load * (1.0 + self.headroom))
        elif self.mode in {"wl_quantile_forecast_only", "wl_quantile_full"}:
            target = capacity_from_quantile(
                rate=rate,
                mean_exec_s=self.cfg.mean_exec_s,
                max_instances=self.cfg.max_instances,
                epsilon=self.epsilon,
                lead_time_s=self.cfg.lead_time_s,
            )
            if self.mode == "wl_quantile_full":
                curr_load = state.busy_instances + state.queue_length
                corrected = math.ceil(curr_load * (1.0 + self.headroom))
                target = max(target, corrected)
        else:  # wl_full
            cap_forecast = capacity_from_rate(
                rate=rate,
                mean_exec_s=self.cfg.mean_exec_s,
                headroom=self.headroom,
                max_instances=self.cfg.max_instances,
            )
            curr_load = state.busy_instances + state.queue_length
            cap_corr = math.ceil(curr_load * (1.0 + self.headroom))
            target = max(cap_forecast, cap_corr)

        return max(0, min(self.cfg.max_instances, target))


def build_config(
    req: RunRequest | CompareRequest | RealTraceRunRequest,
    *,
    duration_s: float | None = None,
    mean_exec_s: float | None = None,
) -> SimConfig:
    """Build a SimConfig applying any requested overrides."""
    kwargs: dict[str, Any] = {}
    if req.decision_interval_s is not None:
        kwargs["decision_interval_s"] = req.decision_interval_s
    if req.init_time_s is not None:
        kwargs["init_time_s"] = req.init_time_s
    requested_mean_exec_s = (
        mean_exec_s if mean_exec_s is not None else req.mean_exec_s
    )
    if requested_mean_exec_s is not None:
        kwargs["mean_exec_s"] = requested_mean_exec_s
    requested_duration = duration_s or getattr(req, "duration_s", None)
    if requested_duration is not None:
        kwargs["duration_s"] = requested_duration
    if req.idle_timeout_s is not None:
        kwargs["idle_timeout_s"] = req.idle_timeout_s
    if req.max_instances is not None:
        kwargs["max_instances"] = req.max_instances

    return SimConfig(**kwargs)


def instantiate_policy(
    policy_name: str,
    trace: list[Request],
    cfg: SimConfig,
    fixed_n: Optional[int] = 5,
    headroom: float = 0.5,
    model: str = "ewma",
    epsilon: float = 0.05,
    seasonal_period_s: Optional[float] = None,
) -> tuple[Policy, Optional[dict[float, float]]]:
    """Create a policy instance and optionally return its forecast tracker."""
    forecast_tracker: Optional[dict[float, float]] = None

    if policy_name == "no_warming":
        policy = NoWarming()
    elif policy_name == "fixed":
        n = fixed_n if fixed_n is not None else 5
        policy = FixedWarming(n=n)
    elif policy_name == "reactive":
        policy = Reactive()
    elif policy_name == "target_tracking":
        policy = TargetTracking(
            max_instances=cfg.max_instances,
            concurrency_per_instance=cfg.concurrency_per_instance,
        )
    elif policy_name == "scheduled":
        policy = Scheduled(cfg=cfg, headroom=headroom)
    elif policy_name == "hybrid_histogram":
        policy = HybridHistogram(cfg=cfg, headroom=headroom)
    elif policy_name in (
        "wl_forecast_only",
        "wl_correction_only",
        "wl_full",
        "wl_littles_law",
        "wl_quantile_forecast_only",
        "wl_quantile_full",
    ):
        p = WarmLambdaHybridPolicy(
            mode=policy_name,
            cfg=cfg,
            headroom=headroom,
            model=model,
            epsilon=epsilon,
            seasonal_period_s=seasonal_period_s,
        )
        forecast_tracker = p.forecast_history
        policy = p
    elif policy_name == "oracle":
        policy = Oracle(trace=trace, cfg=cfg)
    else:
        raise ValueError(f"Unsupported policy type: '{policy_name}'")

    return policy, forecast_tracker


def sanitize_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Replace float NaN with None for valid JSON serialization."""
    sanitized: dict[str, Any] = {}
    for k, v in metrics.items():
        if isinstance(v, float) and math.isnan(v):
            sanitized[k] = None
        else:
            sanitized[k] = v
    return sanitized


def downsample_intervals(
    raw_intervals: list[Any],
    forecast_tracker: Optional[dict[float, float]],
    max_points: int = 500,
) -> list[IntervalPoint]:
    """Convert IntervalRecords to IntervalPoint models downsampled to max_points."""
    points: list[IntervalPoint] = []
    for rec in raw_intervals:
        fc_rate = forecast_tracker.get(rec.t) if forecast_tracker else None
        points.append(
            IntervalPoint(
                t=rec.t,
                arrivals_in_window=rec.arrivals_in_window,
                forecast_rate=fc_rate,
                predicted_q90_requests=_forecast_q90_requests(rec),
                target=rec.target,
                ready=rec.ready,
                busy=rec.busy,
                queue_length=rec.queue_length,
            )
        )

    if len(points) <= max_points:
        return points

    step = (len(points) - 1) / (max_points - 1)
    sampled_indices = {int(round(i * step)) for i in range(max_points)}
    sampled_indices.add(len(points) - 1)
    sorted_indices = sorted(sampled_indices)
    return [points[i] for i in sorted_indices]


def build_capacity_plan(
    result: SimResult,
    cfg: SimConfig,
    max_points: int = 1000,
) -> tuple[list[CapacityPlanPoint], float]:
    """Serialize the complete plan, grouping adjacent intervals when needed."""
    records = result.intervals
    resolution = cfg.decision_interval_s
    group_size = max(1, math.ceil(len(records) / max_points))
    points: list[CapacityPlanPoint] = []
    for offset in range(0, len(records), group_size):
        group = records[offset:offset + group_size]
        q90_values = [_forecast_q90_requests(item) for item in group]

        def average(values: list[float | None]) -> float | None:
            present = [value for value in values if value is not None]
            return sum(present) / len(present) if present else None

        points.append(CapacityPlanPoint(
            t_start=group[0].t_start,
            t_end=group[-1].t_end,
            observed_requests=sum(item.observed_requests for item in group),
            predicted_requests=(
                sum(item.predicted_requests for item in group if item.predicted_requests is not None)
                if any(item.predicted_requests is not None for item in group) else None
            ),
            predicted_q90_requests=(
                sum(value for value in q90_values if value is not None)
                if any(value is not None for value in q90_values)
                else None
            ),
            recommended_warm_instances=round(sum(item.recommended_warm for item in group) / len(group)),
            ready_instances=round(sum(item.ready_instances for item in group) / len(group)),
            cold_starts=sum(item.cold_starts for item in group),
            avg_latency_s=average([item.avg_latency_s for item in group]),
            p95_latency_s=average([item.p95_latency_s for item in group]),
            dropped_requests=sum(item.dropped_requests for item in group),
            shortfall_instances=round(sum(item.shortfall for item in group) / len(group)),
        ))
    return points, resolution * group_size


def _forecast_q90_requests(record: IntervalRecord) -> float | None:
    """Return a q90 request-count forecast from the active predictor."""
    if record.forecast_rate is None:
        return None
    forecast_mean = max(
        0.0,
        float(record.forecast_rate) * max(0.0, record.t_end - record.t_start),
    )
    return float(poisson.ppf(0.9, forecast_mean))


def _forecast_q90_method(model: str) -> str:
    if model == "hgb_q90":
        return (
            "Poisson q90 treats the hgb_q90 rate output as the Poisson mean; "
            "this is an exploratory, potentially conservative diagnostic, "
            "not a calibrated predictive interval."
        )
    return (
        "Poisson q90 from the selected point forecast, assuming independent "
        "Poisson arrivals per window; empirical coverage is not guaranteed."
    )


def build_plan_summary(
    result: SimResult,
    metrics: dict[str, Any],
    cfg: SimConfig,
    model: str = "ewma",
) -> dict[str, Any]:
    """Return plain-number capacity-plan summary values."""
    plans = result.intervals
    forecast_pairs = [
        (item.observed_requests, prediction)
        for item in plans
        if (prediction := _forecast_q90_requests(item)) is not None
    ]
    return {
        "total_cold_starts": int(metrics["cold_start_count"]),
        "cold_start_rate": float(metrics["cold_start_rate"]) if not math.isnan(metrics["cold_start_rate"]) else None,
        "mean_latency_s": float(metrics["mean_latency_s"]) if not math.isnan(metrics["mean_latency_s"]) else None,
        "p95_latency_s": float(metrics["p95_latency_s"]) if not math.isnan(metrics["p95_latency_s"]) else None,
        "average_recommended_warm": float(sum(item.recommended_warm for item in plans) / len(plans)) if plans else 0.0,
        "peak_recommended_warm": int(max((item.recommended_warm for item in plans), default=0)),
        "intervals_with_shortfall": int(sum(item.shortfall > 0 for item in plans)),
        "intervals_with_waste": int(sum(
            item.ready_instances > max(0, math.ceil(
                item.observed_requests / max(item.t_end - item.t_start, 1e-12)
                * cfg.mean_exec_s
            )) * 2
            for item in plans
        )),
        "forecast_q90_coverage": (
            sum(actual <= predicted for actual, predicted in forecast_pairs)
            / len(forecast_pairs)
            if forecast_pairs else None
        ),
        "forecast_q90_windows": len(forecast_pairs),
        "forecast_q90_method": _forecast_q90_method(model),
    }


def build_assumption_set(
    cfg: SimConfig,
    *,
    policy_name: str,
    model: str,
    active_forecaster: str | None,
    seed: int,
    trace_source: str,
    trace_assumptions: str,
    trace_metadata: dict[str, Any],
    headroom: float,
    epsilon: float,
) -> dict[str, Any]:
    """Describe the exact simulator and workload assumptions for one run."""
    return {
        "label": "SIMULATED",
        "seed": seed,
        "trace_source": trace_source,
        "trace_assumptions": trace_assumptions,
        "trace_metadata": trace_metadata,
        "policy": policy_name,
        "requested_forecaster": model,
        "active_forecaster": active_forecaster,
        "headroom": headroom,
        "epsilon": epsilon,
        "configuration": asdict(cfg),
        "q90_method": _forecast_q90_method(model),
    }


def _execute_policy(
    trace: list[Request],
    cfg: SimConfig,
    *,
    policy_name: str,
    fixed_n: int | None,
    headroom: float,
    model: str,
    epsilon: float,
    seed: int,
    trace_source: str,
    trace_assumptions: str,
    trace_metadata: dict[str, Any],
) -> dict[str, Any]:
    try:
        policy, forecast_tracker = instantiate_policy(
            policy_name=policy_name,
            trace=trace,
            cfg=cfg,
            fixed_n=fixed_n,
            headroom=headroom,
            model=model,
            epsilon=epsilon,
        )
    except (FileNotFoundError, RuntimeError) as error:
        logger.warning(
            "Policy initialization unavailable (policy=%s, model=%s): %s",
            policy_name,
            model,
            error,
        )
        raise HTTPException(status_code=503, detail=str(error)) from error
    result = simulate(trace, policy, cfg)
    raw_metrics = compute_metrics(result, cfg)
    metrics = sanitize_metrics(raw_metrics)
    intervals = downsample_intervals(
        raw_intervals=result.intervals,
        forecast_tracker=forecast_tracker,
        max_points=500,
    )
    capacity_plan, plan_resolution_s = build_capacity_plan(result, cfg)
    summary = build_plan_summary(result, raw_metrics, cfg, model)
    active_forecaster = getattr(
        getattr(policy, "forecaster", None), "name", None
    )
    return {
        "metrics": metrics,
        "active_forecaster": active_forecaster,
        "assumption_set": build_assumption_set(
            cfg,
            policy_name=policy_name,
            model=model,
            active_forecaster=active_forecaster,
            seed=seed,
            trace_source=trace_source,
            trace_assumptions=trace_assumptions,
            trace_metadata=trace_metadata,
            headroom=headroom,
            epsilon=epsilon,
        ),
        "intervals": intervals,
        "capacity_plan": capacity_plan,
        "summary": summary,
        "plan_resolution_s": plan_resolution_s,
    }


def run_single_simulation(req: RunRequest) -> dict[str, Any]:
    """Run one simulation scenario and return config, metrics, and intervals."""
    started = time.perf_counter()
    cfg = build_config(req)
    trace = generate_trace(req.scenario, cfg, req.seed)

    policy_result = _execute_policy(
        trace,
        cfg,
        policy_name=req.policy,
        fixed_n=req.fixed_n,
        headroom=req.headroom,
        model=req.model,
        epsilon=req.epsilon,
        seed=req.seed,
        trace_source="synthetic scenario",
        trace_assumptions="NHPP arrivals generated from the selected synthetic rate function.",
        trace_metadata={"scenario": req.scenario},
    )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    logger.info(
        "Completed /run scenario=%s policy=%s model=%s seed=%d duration_s=%.1f requests=%d elapsed_ms=%.1f",
        req.scenario,
        req.policy,
        req.model,
        req.seed,
        cfg.duration_s,
        len(trace),
        elapsed_ms,
    )

    config_dict = {
        "duration_s": cfg.duration_s,
        "model": req.model,
        "init_time_s": cfg.init_time_s,
        "mean_exec_s": cfg.mean_exec_s,
        "idle_timeout_s": cfg.idle_timeout_s,
        "max_instances": cfg.max_instances,
        "concurrency_per_instance": cfg.concurrency_per_instance,
        "decision_interval_s": cfg.decision_interval_s,
        "lead_time_s": cfg.lead_time_s,
        "active_forecaster": policy_result["active_forecaster"],
    }

    return {
        "config": config_dict,
        **policy_result,
    }


def run_comparison(req: CompareRequest) -> dict[str, Any]:
    """Run multiple policies on the exact same trace and compare metrics."""
    started = time.perf_counter()
    cfg = build_config(req)
    trace = generate_trace(req.scenario, cfg, req.seed)

    results: dict[str, Any] = {}

    for pol_name in req.policies:
        results[pol_name] = _execute_policy(
            trace,
            cfg,
            policy_name=pol_name,
            fixed_n=req.fixed_n,
            headroom=req.headroom,
            model=req.model,
            epsilon=req.epsilon,
            seed=req.seed,
            trace_source="synthetic scenario",
            trace_assumptions="NHPP arrivals generated from the selected synthetic rate function.",
            trace_metadata={"scenario": req.scenario},
        )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    logger.info(
        "Completed /compare scenario=%s policies=%s model=%s seed=%d duration_s=%.1f requests=%d elapsed_ms=%.1f",
        req.scenario,
        ",".join(req.policies),
        req.model,
        req.seed,
        cfg.duration_s,
        len(trace),
        elapsed_ms,
    )

    return {
        "scenario": req.scenario,
        "seed": req.seed,
        "results": results,
    }


def run_real_trace_comparison(req: RealTraceRunRequest) -> dict[str, Any]:
    """Run selected policies against a local Azure Functions Trace function."""
    started = time.perf_counter()
    minutes_per_day = req.end_minute - req.start_minute
    duration_s = (req.end_day - req.start_day + 1) * minutes_per_day * 60.0
    try:
        trace = generate_real_trace(
            req.function_id,
            (req.start_day, req.end_day),
            seed=req.seed,
            data_dir=DEFAULT_DATA_DIR,
            minute_range=(req.start_minute, req.end_minute),
        )
    except FileNotFoundError as error:
        logger.warning("Real trace dataset unavailable: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error
    except KeyError as error:
        logger.warning("Real trace function not found: %s", error)
        raise HTTPException(status_code=404, detail=str(error)) from error

    duration_files = discover_duration_files(DEFAULT_DATA_DIR)
    daily_means: list[float] = []
    for day in range(req.start_day, req.end_day + 1):
        duration_path = duration_files.get(day)
        if duration_path is None:
            continue
        stats = load_duration_stats(duration_path, {req.function_id})
        if req.function_id in stats:
            daily_means.append(stats[req.function_id][0])
    if req.mean_exec_s is not None:
        mean_exec_s = req.mean_exec_s
    elif daily_means:
        mean_exec_s = sum(daily_means) / len(daily_means)
    else:
        mean_exec_s = DEFAULT_MEAN_EXEC_S
    cfg = build_config(
        req,
        duration_s=duration_s,
        mean_exec_s=mean_exec_s,
    )
    trace_assumptions = (
        "Azure Functions Trace 2019 minute counts are expanded uniformly "
        "within each minute using the supplied seed; duration statistics are "
        "used when available, otherwise the documented lognormal fallback applies."
    )
    results = {
        policy_name: _execute_policy(
            trace,
            cfg,
            policy_name=policy_name,
            fixed_n=req.fixed_n,
            headroom=req.headroom,
            model=req.model,
            epsilon=req.epsilon,
            seed=req.seed,
            trace_source="Azure Functions Trace 2019",
            trace_assumptions=trace_assumptions,
            trace_metadata={
                "function_id": list(req.function_id),
                "start_day": req.start_day,
                "end_day": req.end_day,
                "start_minute": req.start_minute,
                "end_minute": req.end_minute,
                "request_count": len(trace),
            },
        )
        for policy_name in req.policies
    }
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    logger.info(
        "Completed /api/real-trace/run function=%s days=%d-%d policies=%s requests=%d elapsed_ms=%.1f",
        req.function_id[2][:8],
        req.start_day,
        req.end_day,
        ",".join(req.policies),
        len(trace),
        elapsed_ms,
    )
    return {
        "scenario": "azure_functions_trace_2019",
        "seed": req.seed,
        "results": results,
        "trace_metadata": {
            "function_id": list(req.function_id),
            "start_day": req.start_day,
            "end_day": req.end_day,
            "start_minute": req.start_minute,
            "end_minute": req.end_minute,
            "request_count": len(trace),
        },
    }


def get_results_summary() -> dict[str, Any]:
    """Aggregate results/final_metrics.csv by scenario and policy (mean, std)."""
    csv_path = Path(__file__).resolve().parents[2] / "results" / "final_metrics.csv"
    if not csv_path.exists():
        logger.warning("Summary CSV not found at %s", csv_path)
        raise HTTPException(
            status_code=404,
            detail="results/final_metrics.csv not found",
        )

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        logger.exception("Failed to read results summary CSV at %s", csv_path)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read results/final_metrics.csv: {exc}",
        )

    required_cols = {"scenario", "policy"}
    if not required_cols.issubset(df.columns):
        raise HTTPException(
            status_code=500,
            detail="CSV missing required 'scenario' or 'policy' columns",
        )

    # Metric columns to aggregate
    candidate_metrics = [
        "cold_start_rate",
        "utilization",
        "mean_latency_s",
        "p50_latency_s",
        "p95_latency_s",
        "p99_latency_s",
        "dropped_rate",
    ]
    numeric_cols = [c for c in candidate_metrics if c in df.columns]

    agg_df = df.groupby(["scenario", "policy"])[numeric_cols].agg(["mean", "std"])

    summary_tree: dict[str, dict[str, dict[str, Any]]] = {}
    for (scenario, policy), row in agg_df.iterrows():
        sc = str(scenario)
        pol = str(policy)
        if sc not in summary_tree:
            summary_tree[sc] = {}
        summary_tree[sc][pol] = {}
        for col in numeric_cols:
            mean_val = row[(col, "mean")]
            std_val = row[(col, "std")]
            summary_tree[sc][pol][col] = {
                "mean": None if pd.isna(mean_val) else float(mean_val),
                "std": None if pd.isna(std_val) else float(std_val),
            }

    return summary_tree


def get_benchmark_summary(
    csv_path: Path = BENCHMARK_V2_CSV,
) -> dict[str, Any]:
    """Load benchmark-v2 rows and compute paired gap-closed confidence intervals."""
    if not csv_path.is_file():
        logger.info("Benchmark summary CSV not present at %s", csv_path)
        raise HTTPException(
            status_code=404,
            detail=(
                f"{csv_path} not found; run python -m "
                "experiments.run_benchmark_v2 first."
            ),
        )
    try:
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as error:
        logger.exception("Failed to read benchmark-v2 CSV at %s", csv_path)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read benchmark-v2 CSV: {error}",
        ) from error
    if not rows:
        logger.warning("Benchmark-v2 CSV at %s is empty", csv_path)
        raise HTTPException(
            status_code=404,
            detail=f"{csv_path} contains no benchmark rows.",
        )
    from experiments.summarize_benchmark_v2 import build_benchmark_summary_payload

    try:
        return build_benchmark_summary_payload(rows)
    except (KeyError, ValueError) as error:
        logger.exception("Failed to summarize benchmark-v2 rows from %s", csv_path)
        raise HTTPException(
            status_code=500,
            detail=f"Could not summarize benchmark-v2 rows: {error}",
        ) from error
