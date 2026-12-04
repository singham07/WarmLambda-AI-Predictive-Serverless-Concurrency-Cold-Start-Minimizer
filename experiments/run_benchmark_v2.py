"""Scale-to-zero benchmark and one-factor-at-a-time sensitivity sweep.

Run from the repository root with ``python -m experiments.run_benchmark_v2``.
The benchmark covers every registered synthetic scenario plus one active
minute from each selected Azure Functions workload stratum. The public trace
dataset must be extracted under ``data/azure``; use ``--synthetic-only`` to
run without it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from backend.api.services import instantiate_policy
from backend.warmlambda.core.config import SimConfig
from backend.warmlambda.core.metrics import compute_burst_metrics, compute_metrics
from backend.warmlambda.core.real_traces import (
    DEFAULT_EXEC_SIGMA,
    DEFAULT_MEAN_EXEC_S,
    DEFAULT_DATA_DIR,
    FunctionId,
    discover_duration_files,
    discover_invocation_files,
    iter_invocation_rows,
    load_duration_stats,
)
from backend.warmlambda.core.simulator import SimResult, simulate
from backend.warmlambda.core.stats import (
    MIN_BOOTSTRAP_RESAMPLES,
    cold_starts_avoided_per_extra_instance_second,
    gap_closed,
)
from backend.warmlambda.core.traffic import SCENARIOS, Request, generate_trace


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
DEFAULT_CSV = RESULTS_DIR / "benchmark_v2.csv"
DEFAULT_FIGURE = RESULTS_DIR / "benchmark_v2_outcomes.png"
DEFAULT_SUMMARY = RESULTS_DIR / "summary_v2.md"
DEFAULT_PARETO_COLD_FIGURE = RESULTS_DIR / "benchmark_v2_pareto_cold_starts.png"
DEFAULT_PARETO_P99_FIGURE = RESULTS_DIR / "benchmark_v2_pareto_p99.png"
DEFAULT_MANIFEST = ROOT / "models" / "training" / "selected_functions.json"

INIT_TIMES = (0.3, 1.0, 3.0, 5.0)
IDLE_TIMEOUTS = (5.0, 10.0, 30.0)
DECISION_INTERVALS = (5.0, 10.0, 20.0)
EPSILONS = (0.01, 0.05, 0.1)
HEADROOMS = (0.25, 0.5, 1.0)
WARM_COST_WEIGHTS = (0.25, 0.5, 1.0)
BASELINES = (
    "no_warming",
    "fixed_5",
    "reactive",
    "target_tracking",
    "scheduled",
    "hybrid_histogram",
    "oracle",
)
CANDIDATES = ("wl_full", "wl_quantile_full")
TIE_RELATIVE_TOLERANCE = 0.01

METRIC_OBJECTIVES: dict[str, tuple[str, str]] = {
    "p50_latency_s": ("p50 latency", "lower"),
    "p95_latency_s": ("p95 latency", "lower"),
    "p99_latency_s": ("p99 latency", "lower"),
    "cold_start_rate": ("cold-start rate", "lower"),
    "burst_cold_starts": ("burst cold starts", "lower"),
    "slo_violation_rate": ("SLO violation rate", "lower"),
    "dropped_rate": ("drop rate", "lower"),
    "total_cost": ("total cost", "lower"),
    "utilization": ("utilization", "higher"),
}


@dataclass(frozen=True)
class SweepCase:
    case_id: str
    sweep_axis: str
    sweep_value: str
    init_time_s: float
    idle_timeout_s: float
    decision_interval_s: float
    epsilon: float
    headroom: float
    warm_cost_weight: float


@dataclass(frozen=True)
class BenchmarkWorkload:
    workload_id: str
    workload_type: str
    scenario: str
    trace: list[Request]
    duration_s: float
    mean_exec_s: float
    function_id: str = ""
    trace_slice: str = ""


@dataclass(frozen=True)
class RealWorkloadSpec:
    workload_id: str
    stratum: str
    function_id: FunctionId
    day: int
    minute: int
    invocation_count: int
    mean_exec_s: float
    exec_sigma: float


def build_sweep_cases() -> list[SweepCase]:
    """Build lifecycle grid plus one-factor sensitivity cases around defaults."""
    cases: list[SweepCase] = []

    def add(
        axis: str,
        value: str,
        *,
        init_time_s: float = 1.0,
        idle_timeout_s: float = 10.0,
        decision_interval_s: float = 10.0,
        epsilon: float = 0.05,
        headroom: float = 0.5,
        warm_cost_weight: float = 1.0,
    ) -> None:
        cases.append(SweepCase(
            case_id=f"case_{len(cases) + 1:03d}",
            sweep_axis=axis,
            sweep_value=value,
            init_time_s=init_time_s,
            idle_timeout_s=idle_timeout_s,
            decision_interval_s=decision_interval_s,
            epsilon=epsilon,
            headroom=headroom,
            warm_cost_weight=warm_cost_weight,
        ))

    for init_time_s in INIT_TIMES:
        for idle_timeout_s in IDLE_TIMEOUTS:
            add(
                "init_idle",
                f"init={init_time_s:g};idle={idle_timeout_s:g}",
                init_time_s=init_time_s,
                idle_timeout_s=idle_timeout_s,
            )
    for value in DECISION_INTERVALS:
        add("decision_interval_s", f"{value:g}", decision_interval_s=value)
    for value in EPSILONS:
        add("epsilon", f"{value:g}", epsilon=value)
    for value in HEADROOMS:
        add("headroom", f"{value:g}", headroom=value)
    for value in WARM_COST_WEIGHTS:
        add("warm_cost_weight", f"{value:g}", warm_cost_weight=value)
    return cases


def _function_id_text(function_id: FunctionId) -> str:
    return "|".join(function_id)


def load_real_workload_specs(
    data_dir: Path,
    manifest_path: Path,
    functions_per_stratum: int,
) -> list[RealWorkloadSpec]:
    """Find selected functions' first active minute in a single dataset pass."""
    if functions_per_stratum < 1:
        raise ValueError("functions_per_stratum must be at least 1")
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Selected-function manifest not found at {manifest_path}; "
            "run python -m experiments.select_functions after installing the dataset."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = manifest.get("selected")
    if not isinstance(selected, dict):
        raise ValueError(f"{manifest_path} must contain a 'selected' object")

    selected_strata: dict[FunctionId, list[str]] = {}
    for stratum in ("steady", "diurnal", "bursty_sparse", "high_volume"):
        entries = selected.get(stratum, [])
        if len(entries) < functions_per_stratum:
            raise ValueError(
                f"Manifest stratum {stratum!r} has {len(entries)} entries; "
                f"requested {functions_per_stratum}"
            )
        for entry in entries[:functions_per_stratum]:
            function_id = (
                str(entry["HashOwner"]),
                str(entry["HashApp"]),
                str(entry["HashFunction"]),
            )
            selected_strata.setdefault(function_id, []).append(stratum)

    invocation_files = discover_invocation_files(data_dir)
    remaining = set(selected_strata)
    first_active: dict[FunctionId, tuple[int, int, int]] = {}
    for day, path in sorted(invocation_files.items()):
        if not remaining:
            break
        for function_id, counts in iter_invocation_rows(path, remaining):
            active_minutes = np.flatnonzero(counts)
            if len(active_minutes):
                minute = int(active_minutes[0])
                first_active[function_id] = (day, minute, int(counts[minute]))
                remaining.remove(function_id)
    if remaining:
        raise ValueError(
            "Selected Azure functions have no invocations in the trace: "
            f"{sorted(remaining)[:3]}"
        )

    duration_files = discover_duration_files(data_dir)
    duration_stats: dict[FunctionId, tuple[float, float]] = {}
    for day in sorted({value[0] for value in first_active.values()}):
        day_ids = {
            function_id
            for function_id, location in first_active.items()
            if location[0] == day
        }
        duration_path = duration_files.get(day)
        if duration_path is not None:
            duration_stats.update(load_duration_stats(duration_path, day_ids))

    specs: list[RealWorkloadSpec] = []
    for function_id, strata in selected_strata.items():
        day, minute, count = first_active[function_id]
        mean_exec_s, exec_sigma = duration_stats.get(
            function_id,
            (DEFAULT_MEAN_EXEC_S, DEFAULT_EXEC_SIGMA),
        )
        for stratum in strata:
            specs.append(RealWorkloadSpec(
                workload_id=f"azure_{stratum}_{function_id[2][:8]}",
                stratum=stratum,
                function_id=function_id,
                day=day,
                minute=minute,
                invocation_count=count,
                mean_exec_s=mean_exec_s,
                exec_sigma=exec_sigma,
            ))
    return specs


def generate_real_workloads(
    specs: list[RealWorkloadSpec],
    seed: int,
) -> list[BenchmarkWorkload]:
    """Expand cached real-minute specifications with a reproducible seed."""
    workloads: list[BenchmarkWorkload] = []
    for spec in specs:
        rng = np.random.default_rng(seed)
        arrivals = rng.uniform(0.0, 60.0, size=spec.invocation_count)
        mu = math.log(spec.mean_exec_s) - 0.5 * spec.exec_sigma**2
        durations = rng.lognormal(mu, spec.exec_sigma, size=spec.invocation_count)
        order = np.argsort(arrivals, kind="stable")
        trace = [
            Request(
                id=index,
                arrival_s=float(arrivals[position]),
                exec_s=float(durations[position]),
            )
            for index, position in enumerate(order)
        ]
        workloads.append(BenchmarkWorkload(
            workload_id=spec.workload_id,
            workload_type="real",
            scenario=f"azure_{spec.stratum}",
            trace=trace,
            duration_s=60.0,
            mean_exec_s=float(np.mean(durations)) if len(durations) else spec.mean_exec_s,
            function_id=_function_id_text(spec.function_id),
            trace_slice=f"day={spec.day};minute={spec.minute}",
        ))
    return workloads


def load_real_workloads(
    data_dir: Path = DEFAULT_DATA_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
    functions_per_stratum: int = 1,
    seed: int = 0,
) -> list[BenchmarkWorkload]:
    """Load first-active-minute workloads from each selected stratum."""
    specs = load_real_workload_specs(
        data_dir,
        manifest_path,
        functions_per_stratum,
    )
    return generate_real_workloads(specs, seed)


def load_synthetic_workloads(seed: int) -> list[BenchmarkWorkload]:
    """Generate one deterministic 1-hour trace for every registered scenario."""
    workloads: list[BenchmarkWorkload] = []
    for scenario in SCENARIOS:
        trace_cfg = SimConfig(duration_s=3600.0)
        trace = generate_trace(scenario, trace_cfg, seed)
        workloads.append(BenchmarkWorkload(
            workload_id=f"synthetic_{scenario}",
            workload_type="synthetic",
            scenario=scenario,
            trace=trace,
            duration_s=trace_cfg.duration_s,
            mean_exec_s=trace_cfg.mean_exec_s,
        ))
    return workloads


def _make_config(workload: BenchmarkWorkload, case: SweepCase) -> SimConfig:
    return SimConfig(
        duration_s=workload.duration_s,
        init_time_s=case.init_time_s,
        idle_timeout_s=case.idle_timeout_s,
        decision_interval_s=case.decision_interval_s,
        mean_exec_s=workload.mean_exec_s,
        warm_cost_weight=case.warm_cost_weight,
        busy_cost_weight=1.0,
    )


def _cost_for_mode(metrics: dict[str, Any], cost_mode: str, ratio: float) -> float:
    if cost_mode == "dimensionless":
        return float(metrics["total_cost"])
    if cost_mode == "aws-like-assumed":
        return (
            float(metrics["busy_instance_seconds"])
            + ratio * float(metrics["idle_warm_instance_seconds"])
            + float(metrics["init_instance_seconds"])
        )
    raise ValueError(f"Unknown cost mode: {cost_mode}")


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _outcome(candidate: Any, baseline: Any, objective: str) -> str:
    if not _finite_number(candidate) or not _finite_number(baseline):
        return "unavailable"
    candidate_value = float(candidate)
    baseline_value = float(baseline)
    tolerance = (
        TIE_RELATIVE_TOLERANCE
        * max(abs(candidate_value), abs(baseline_value))
        + 1e-12
    )
    if abs(candidate_value - baseline_value) <= tolerance:
        return "tie"
    if objective == "lower":
        return "win" if candidate_value < baseline_value else "loss"
    return "win" if candidate_value > baseline_value else "loss"


def _run_policy(
    policy_name: str,
    trace: list[Request],
    cfg: SimConfig,
    case: SweepCase,
    cost_mode: str,
    slo_s: float,
) -> tuple[dict[str, Any], SimResult]:
    policy_type = "fixed" if policy_name == "fixed_5" else policy_name
    policy, _ = instantiate_policy(
        policy_name=policy_type,
        trace=trace,
        cfg=cfg,
        fixed_n=5,
        headroom=case.headroom,
        epsilon=case.epsilon,
        model="ewma",
    )
    result = simulate(trace, policy, cfg)
    metrics = compute_metrics(result, cfg)
    metrics.update(compute_burst_metrics(result, cfg, slo_s=slo_s))
    metrics["total_cost"] = _cost_for_mode(metrics, cost_mode, case.warm_cost_weight)
    return metrics, result


def run_case(
    workload: BenchmarkWorkload,
    case: SweepCase,
    seed: int,
    cost_mode: str = "dimensionless",
    slo_s: float = 0.5,
) -> list[dict[str, Any]]:
    """Run baselines and applicable WarmLambda candidates on one trace/config."""
    cfg = _make_config(workload, case)
    cost_label = "AWS-like (ASSUMED)" if cost_mode == "aws-like-assumed" else "dimensionless"
    cost_units = (
        "assumed busy-equivalent instance-seconds (not dollars)"
        if cost_mode == "aws-like-assumed" else "dimensionless instance-cost units"
    )
    common = {
        "workload_id": workload.workload_id,
        "workload_type": workload.workload_type,
        "scenario": workload.scenario,
        "function_id": workload.function_id,
        "trace_slice": workload.trace_slice,
        "trace_duration_s": workload.duration_s,
        "trace_requests": len(workload.trace),
        "seed": seed,
        "sweep_case_id": case.case_id,
        "sweep_axis": case.sweep_axis,
        "sweep_value": case.sweep_value,
        "init_time_s": case.init_time_s,
        "idle_timeout_s": case.idle_timeout_s,
        "decision_interval_s": case.decision_interval_s,
        "epsilon": case.epsilon,
        "headroom": case.headroom,
        "warm_cost_weight": case.warm_cost_weight,
        "idle_to_busy_cost_ratio": (
            case.warm_cost_weight if cost_mode == "aws-like-assumed" else ""
        ),
        "cost_mode": cost_label,
        "cost_units": cost_units,
        "slo_threshold_s": slo_s,
    }

    policy_names = list(BASELINES)
    if case.sweep_axis != "epsilon":
        policy_names.append("wl_full")
    policy_names.append("wl_quantile_full")

    records: dict[str, dict[str, Any]] = {}
    for policy_name in policy_names:
        metrics, _ = _run_policy(
            policy_name, workload.trace, cfg, case, cost_mode, slo_s
        )
        records[policy_name] = {**common, "policy": policy_name, **metrics}

    oracle_cold_starts = int(records["oracle"]["cold_start_count"])
    for policy_name, record in records.items():
        if int(record["cold_start_count"]) < oracle_cold_starts:
            raise RuntimeError(
                "Oracle cold-start bound violated for "
                f"scenario={workload.scenario!r}, workload={workload.workload_id!r}, "
                f"case={case.case_id!r}, seed={seed}, policy={policy_name!r}: "
                f"oracle={oracle_cold_starts}, policy={record['cold_start_count']}"
            )

    baseline_records = [records[name] for name in BASELINES]
    no_warming = records["no_warming"]
    oracle = records["oracle"]
    no_warming_instance_seconds = sum(
        float(no_warming[key])
        for key in (
            "busy_instance_seconds",
            "idle_warm_instance_seconds",
            "init_instance_seconds",
        )
    )
    for record in records.values():
        record["total_instance_seconds"] = sum(
            float(record[key])
            for key in (
                "busy_instance_seconds",
                "idle_warm_instance_seconds",
                "init_instance_seconds",
            )
        )
        count_gap, count_status = gap_closed(
            no_warming.get("cold_start_count"),
            record.get("cold_start_count"),
            oracle.get("cold_start_count"),
        )
        p99_gap, p99_status = gap_closed(
            no_warming.get("p99_latency_s"),
            record.get("p99_latency_s"),
            oracle.get("p99_latency_s"),
        )
        record["cold_start_gap_closed"] = count_gap
        record["cold_start_gap_closed_status"] = count_status or "ok"
        record["p99_latency_gap_closed"] = p99_gap
        record["p99_latency_gap_closed_status"] = p99_status or "ok"
        efficiency, efficiency_status = cold_starts_avoided_per_extra_instance_second(
            no_warming.get("cold_start_count"),
            record.get("cold_start_count"),
            no_warming_instance_seconds,
            record["total_instance_seconds"],
        )
        record["cold_starts_avoided_per_extra_instance_second"] = efficiency
        record["cold_starts_per_extra_instance_second_status"] = (
            efficiency_status or "ok"
        )
        for baseline in BASELINES:
            baseline_cost = records[baseline].get("total_cost")
            policy_cost = record.get("total_cost")
            if (
                _finite_number(policy_cost)
                and _finite_number(baseline_cost)
                and float(baseline_cost) != 0.0
            ):
                record[f"cost_ratio_vs_{baseline}"] = (
                    float(policy_cost) / float(baseline_cost)
                )
                record[f"cost_ratio_vs_{baseline}_status"] = "ok"
            else:
                record[f"cost_ratio_vs_{baseline}"] = None
                record[f"cost_ratio_vs_{baseline}_status"] = (
                    "undefined: baseline cost is zero or unavailable"
                )

    for policy_name in CANDIDATES:
        if policy_name not in records:
            continue
        record = records[policy_name]
        for metric, (_, objective) in METRIC_OBJECTIVES.items():
            available_baselines = [
                candidate for candidate in baseline_records
                if _finite_number(candidate.get(metric))
            ]
            if available_baselines:
                best = (
                    min if objective == "lower" else max
                )(available_baselines, key=lambda row: float(row[metric]))
                record[f"{metric}_baseline_policy"] = best["policy"]
                record[f"{metric}_baseline_value"] = best[metric]
                record[f"{metric}_outcome"] = _outcome(
                    record.get(metric), best[metric], objective
                )
            else:
                record[f"{metric}_baseline_policy"] = ""
                record[f"{metric}_baseline_value"] = ""
                record[f"{metric}_outcome"] = "unavailable"
    return list(records.values())


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    if not rows:
        raise ValueError("No benchmark rows to write")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_outcome_figure(rows: list[dict[str, Any]], output_path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    candidates = [row for row in rows if row["policy"] in CANDIDATES]
    if not candidates:
        raise ValueError("No WarmLambda candidate rows available for outcome figure")

    outcome_order = ("win", "tie", "loss")
    colors = {"win": "#4c9f70", "tie": "#9aa0a6", "loss": "#d65a5a"}
    labels = [METRIC_OBJECTIVES[metric][0] for metric in METRIC_OBJECTIVES]
    totals = {
        metric: {
            outcome: sum(row.get(f"{metric}_outcome") == outcome for row in candidates)
            for outcome in outcome_order
        }
        for metric in METRIC_OBJECTIVES
    }

    sweep_values: list[tuple[str, str]] = []
    for row in candidates:
        key = (str(row["sweep_axis"]), str(row["sweep_value"]))
        if key not in sweep_values:
            sweep_values.append(key)
    heatmap = np.zeros((len(sweep_values), len(METRIC_OBJECTIVES)), dtype=float)
    cell_counts: dict[tuple[int, int], dict[str, int]] = {}
    for row_index, key in enumerate(sweep_values):
        subset = [
            row for row in candidates
            if (str(row["sweep_axis"]), str(row["sweep_value"])) == key
        ]
        for column_index, metric in enumerate(METRIC_OBJECTIVES):
            counts = {
                outcome: sum(row.get(f"{metric}_outcome") == outcome for row in subset)
                for outcome in outcome_order
            }
            cell_counts[(row_index, column_index)] = counts
            compared = sum(counts.values())
            heatmap[row_index, column_index] = (
                (counts["win"] - counts["loss"]) / compared if compared else 0.0
            )

    figure_height = max(8.0, 0.34 * len(sweep_values))
    figure, (overall_axis, sweep_axis) = plt.subplots(
        1,
        2,
        figsize=(17, figure_height),
        gridspec_kw={"width_ratios": [1.0, 2.0]},
        constrained_layout=True,
    )

    y_positions = np.arange(len(METRIC_OBJECTIVES))
    left = np.zeros(len(METRIC_OBJECTIVES))
    for outcome in outcome_order:
        counts = np.array([totals[metric][outcome] for metric in METRIC_OBJECTIVES])
        overall_axis.barh(
            y_positions,
            counts,
            left=left,
            color=colors[outcome],
            label=outcome.title(),
        )
        left += counts
    overall_axis.set_yticks(y_positions, labels)
    overall_axis.invert_yaxis()
    overall_axis.set_xlabel("Comparisons")
    overall_axis.set_title("Overall outcomes")
    overall_axis.legend(loc="lower right")

    image = sweep_axis.imshow(
        heatmap,
        aspect="auto",
        cmap="RdYlGn",
        norm=TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0),
    )
    sweep_axis.set_xticks(np.arange(len(METRIC_OBJECTIVES)), labels, rotation=35, ha="right")
    sweep_axis.set_yticks(
        np.arange(len(sweep_values)),
        [f"{axis}: {value}" for axis, value in sweep_values],
    )
    sweep_axis.set_title("Sensitivity outcomes (W / T / L per cell)")
    for (row_index, column_index), counts in cell_counts.items():
        sweep_axis.text(
            column_index,
            row_index,
            f"{counts['win']}/{counts['tie']}/{counts['loss']}",
            ha="center",
            va="center",
            fontsize=6,
        )
    figure.colorbar(image, ax=sweep_axis, label="(wins - losses) / comparisons")
    figure.suptitle(
        "WarmLambda vs best registered baseline, including Oracle "
        "(descriptive point outcomes; not significance tests)\n"
        f"(1% relative tie band; lower is better except utilization)\n"
        f"Cost mode: {candidates[0]['cost_mode']}",
        fontsize=12,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def run_benchmark(
    workloads: list[BenchmarkWorkload],
    cases: list[SweepCase],
    seed: int,
    cost_mode: str,
    slo_s: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total = len(workloads) * len(cases)
    completed = 0
    for workload in workloads:
        for case in cases:
            rows.extend(run_case(workload, case, seed, cost_mode, slo_s))
            completed += 1
            print(
                f"[benchmark_v2] {completed}/{total}: "
                f"{workload.workload_id} {case.case_id}",
                flush=True,
            )
    return rows


def _run_seed_benchmark(
    seed: int,
    real_specs: list[RealWorkloadSpec],
    cases: list[SweepCase],
    cost_mode: str,
    slo_s: float,
) -> list[dict[str, Any]]:
    workloads = load_synthetic_workloads(seed)
    workloads.extend(generate_real_workloads(real_specs, seed))
    return run_benchmark(workloads, cases, seed, cost_mode, slo_s)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--real-functions-per-stratum", type=int, default=5)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Parallel seed workers; completed seeds are checkpointed to a partial CSV.",
    )
    parser.add_argument(
        "--cost-mode",
        choices=("dimensionless", "aws-like-assumed"),
        default="dimensionless",
    )
    parser.add_argument("--slo-s", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument(
        "--pareto-cold-start-figure",
        type=Path,
        default=DEFAULT_PARETO_COLD_FIGURE,
    )
    parser.add_argument(
        "--pareto-p99-figure",
        type=Path,
        default=DEFAULT_PARETO_P99_FIGURE,
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=MIN_BOOTSTRAP_RESAMPLES,
    )
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    args = parser.parse_args()
    if not math.isfinite(args.slo_s) or args.slo_s <= 0:
        parser.error("--slo-s must be finite and greater than zero")
    if args.bootstrap_resamples < MIN_BOOTSTRAP_RESAMPLES:
        parser.error(
            f"--bootstrap-resamples must be at least {MIN_BOOTSTRAP_RESAMPLES}"
        )
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must not contain duplicates")
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    real_specs: list[RealWorkloadSpec] = []
    if not args.synthetic_only:
        try:
            if not args.manifest.is_file():
                raise FileNotFoundError(
                    f"Selected-function manifest not found at {args.manifest}; "
                    "run python -m experiments.select_functions after installing the dataset."
                )
            real_specs = load_real_workload_specs(
                args.data_dir,
                args.manifest,
                args.real_functions_per_stratum,
            )
        except FileNotFoundError as error:
            print(error, file=sys.stderr)
            return 2

    cases = build_sweep_cases()
    rows: list[dict[str, Any]] = []
    partial_path = args.output.with_name(
        f"{args.output.stem}.partial{args.output.suffix}"
    )
    worker_count = min(args.workers, len(args.seeds))
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            seed: executor.submit(
                _run_seed_benchmark,
                seed,
                real_specs,
                cases,
                args.cost_mode,
                args.slo_s,
            )
            for seed in args.seeds
        }
        for index, seed in enumerate(args.seeds):
            seed_rows = futures[seed].result()
            rows.extend(seed_rows)
            write_csv(rows, partial_path)
            print(
                f"[benchmark_v2] completed seed {seed} "
                f"({index + 1}/{len(args.seeds)}); checkpoint: {partial_path}",
                flush=True,
            )
    write_csv(rows, args.output)
    partial_path.unlink(missing_ok=True)
    write_outcome_figure(rows, args.figure)
    from experiments.summarize_benchmark_v2 import generate_benchmark_v2_reports

    generate_benchmark_v2_reports(
        rows,
        summary_path=args.summary,
        cold_starts_path=args.pareto_cold_start_figure,
        p99_path=args.pareto_p99_figure,
        n_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(f"Wrote {len(rows)} rows to {args.output}")
    print(f"Wrote win/tie/loss figure to {args.figure}")
    print(f"Wrote statistical summary to {args.summary}")
    print(
        "Wrote Pareto figures to "
        f"{args.pareto_cold_start_figure} and {args.pareto_p99_figure}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
