from __future__ import annotations

import csv
import math
from pathlib import Path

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
    run_case,
    write_csv,
    write_outcome_figure,
)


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

    csv_path = tmp_path / "benchmark.csv"
    figure_path = tmp_path / "outcomes.png"
    write_csv(rows, csv_path)
    write_outcome_figure(rows, figure_path)

    with csv_path.open(newline="", encoding="utf-8") as handle:
        written = list(csv.DictReader(handle))
    assert len(written) == len(rows)
    assert figure_path.is_file() and figure_path.stat().st_size > 0
