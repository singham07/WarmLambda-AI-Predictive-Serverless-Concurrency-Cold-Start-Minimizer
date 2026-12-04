from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from backend.warmlambda.core.real_traces import (
    FUNCTION_ID_FIELDS,
    MINUTE_COLUMNS,
    generate_trace as generate_real_trace,
)
from backend.warmlambda.core.traffic import Request
from experiments.run_benchmark_v2 import (
    BenchmarkWorkload,
    CANDIDATES,
    DECISION_INTERVALS,
    EPSILONS,
    HEADROOMS,
    IDLE_TIMEOUTS,
    INIT_TIMES,
    METRIC_OBJECTIVES,
    SweepCase,
    WARM_COST_WEIGHTS,
    _cost_for_mode,
    _outcome,
    build_sweep_cases,
    generate_real_workloads,
    load_real_workload_specs,
    run_case,
    write_csv,
    write_outcome_figure,
)
from experiments.summarize_benchmark_v2 import generate_benchmark_v2_reports


def test_sweep_covers_requested_values() -> None:
    cases = build_sweep_cases()

    assert {case.init_time_s for case in cases} == set(INIT_TIMES)
    assert {case.idle_timeout_s for case in cases} == set(IDLE_TIMEOUTS)
    assert {case.decision_interval_s for case in cases} == set(DECISION_INTERVALS)
    assert {case.epsilon for case in cases} == set(EPSILONS)
    assert {case.headroom for case in cases} == set(HEADROOMS)
    assert {case.warm_cost_weight for case in cases} == set(WARM_COST_WEIGHTS)


def test_aws_like_cost_is_assumed_idle_to_busy_ratio() -> None:
    metrics = {
        "total_cost": 50.0,
        "busy_instance_seconds": 10.0,
        "idle_warm_instance_seconds": 20.0,
        "init_instance_seconds": 5.0,
    }

    assert _cost_for_mode(metrics, "dimensionless", 0.25) == 50.0
    assert _cost_for_mode(metrics, "aws-like-assumed", 0.25) == 20.0


def test_outcome_tolerance_and_direction() -> None:
    assert _outcome(0.99, 1.0, "lower") == "tie"
    assert _outcome(0.5, 1.0, "lower") == "win"
    assert _outcome(0.5, 1.0, "higher") == "loss"
    assert _outcome(float("nan"), 1.0, "lower") == "unavailable"


def test_real_workload_specs_are_cached_and_seeded_like_loader(tmp_path: Path) -> None:
    function_ids = [
        ("owner-a", "app-a", "steady"),
        ("owner-b", "app-b", "diurnal"),
        ("owner-c", "app-c", "sparse"),
        ("owner-d", "app-d", "volume"),
    ]
    strata = ("steady", "diurnal", "bursty_sparse", "high_volume")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({
            "selected": {
                stratum: [
                    dict(zip(FUNCTION_ID_FIELDS, function_id))
                ]
                for stratum, function_id in zip(strata, function_ids)
            }
        }),
        encoding="utf-8",
    )
    for day in range(1, 15):
        invocation_path = (
            tmp_path / f"invocations_per_function_md.anon.d{day:02d}.csv"
        )
        with invocation_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([*FUNCTION_ID_FIELDS, "Trigger", *MINUTE_COLUMNS])
            for index, function_id in enumerate(function_ids):
                counts = [0] * len(MINUTE_COLUMNS)
                if day == 1:
                    counts[4] = index + 1
                writer.writerow([*function_id, "http", *counts])

        duration_path = (
            tmp_path
            / f"function_durations_percentiles.anon.d{day:02d}.csv"
        )
        with duration_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                *FUNCTION_ID_FIELDS,
                "Average",
                "percentile_Average_25",
                "percentile_Average_75",
            ])
            for function_id in function_ids:
                writer.writerow([*function_id, 200, 100, 300])

    specs = load_real_workload_specs(tmp_path, manifest_path, 1)
    workloads = generate_real_workloads(specs, seed=17)
    expected_trace = generate_real_trace(
        function_ids[0],
        (1, 1),
        seed=17,
        data_dir=tmp_path,
        minute_range=(4, 5),
    )

    assert len(specs) == len(workloads) == 4
    assert workloads[0].scenario == "azure_steady"
    assert workloads[0].trace_slice == "day=1;minute=4"
    assert workloads[0].trace == expected_trace


def test_run_case_reports_metrics_outcomes_and_writes_figure(tmp_path: Path) -> None:
    workload = BenchmarkWorkload(
        workload_id="synthetic_test",
        workload_type="synthetic",
        scenario="test",
        trace=[
            Request(0, 0.0, 0.2),
            Request(1, 20.0, 0.2),
            Request(2, 30.0, 0.2),
        ],
        duration_s=60.0,
        mean_exec_s=0.2,
    )
    case = SweepCase(
        case_id="test_case",
        sweep_axis="warm_cost_weight",
        sweep_value="0.5",
        init_time_s=0.3,
        idle_timeout_s=5.0,
        decision_interval_s=10.0,
        epsilon=0.05,
        headroom=0.5,
        warm_cost_weight=0.5,
    )

    rows = run_case(workload, case, seed=0, cost_mode="aws-like-assumed", slo_s=0.5)

    assert {row["policy"] for row in rows} == {
        "no_warming",
        "fixed_5",
        "reactive",
        "target_tracking",
        "scheduled",
        "hybrid_histogram",
        "oracle",
        *CANDIDATES,
    }
    for row in rows:
        assert all(metric in row for metric in METRIC_OBJECTIVES)
        assert row["cost_mode"] == "AWS-like (ASSUMED)"
        assert "not dollars" in row["cost_units"]
        assert math.isclose(
            row["total_cost"],
            row["busy_instance_seconds"]
            + 0.5 * row["idle_warm_instance_seconds"]
            + row["init_instance_seconds"],
        )
    for candidate in (row for row in rows if row["policy"] in CANDIDATES):
        assert all(
            f"{metric}_outcome" in candidate for metric in METRIC_OBJECTIVES
        )
        assert "cold_start_gap_closed" in candidate
        assert "p99_latency_gap_closed" in candidate
        assert "cold_starts_avoided_per_extra_instance_second" in candidate
        assert "cost_ratio_vs_fixed_5" in candidate

    csv_path = tmp_path / "benchmark.csv"
    figure_path = tmp_path / "outcomes.png"
    write_csv(rows, csv_path)
    write_outcome_figure(rows, figure_path)

    with csv_path.open(newline="", encoding="utf-8") as handle:
        written = list(csv.DictReader(handle))
    assert len(written) == len(rows)
    assert figure_path.is_file() and figure_path.stat().st_size > 0

    summary_path = tmp_path / "summary_v2.md"
    cold_pareto_path = tmp_path / "pareto_cold.png"
    p99_pareto_path = tmp_path / "pareto_p99.png"
    summaries = generate_benchmark_v2_reports(
        rows,
        summary_path=summary_path,
        cold_starts_path=cold_pareto_path,
        p99_path=p99_pareto_path,
    )

    summary_text = summary_path.read_text(encoding="utf-8")
    assert summaries
    assert len(summaries) == len(rows) * (len(rows) - 1) // 2
    assert {
        frozenset((summary["candidate"], summary["baseline"]))
        for summary in summaries
    } == {
        frozenset((first["policy"], second["policy"]))
        for index, first in enumerate(rows)
        for second in rows[index + 1:]
    }
    assert "paired 95% cluster bootstrap" in summary_text
    assert "Every unordered pair of policies" in summary_text
    assert "Δ cost (95% CI)" in summary_text
    assert "Cost ratio" in summary_text
    assert "no significant difference" in summary_text
    assert cold_pareto_path.is_file() and cold_pareto_path.stat().st_size > 0
    assert p99_pareto_path.is_file() and p99_pareto_path.stat().st_size > 0
