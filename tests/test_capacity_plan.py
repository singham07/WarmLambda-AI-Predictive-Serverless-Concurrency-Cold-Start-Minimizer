"""Capacity-plan accounting and API export tests."""

from __future__ import annotations

import csv
import io
import math

from fastapi.testclient import TestClient
from scipy.stats import poisson

from backend.api.main import app
from backend.warmlambda.core.capacity import capacity_from_quantile
from backend.warmlambda.core.config import SimConfig
from backend.warmlambda.core.metrics import compute_metrics
from backend.warmlambda.core.policies.no_warming import NoWarming
from backend.warmlambda.core.simulator import simulate
from backend.warmlambda.core.traffic import Request


def test_quantile_capacity_matches_known_poisson_quantiles() -> None:
    for demand_mean, epsilon, expected_capacity in (
        (0.5, 0.05, 2),
        (2.0, 0.10, 4),
        (2.0, 0.05, 5),
        (10.0, 0.05, 15),
    ):
        capacity = capacity_from_quantile(
            rate=demand_mean,
            mean_exec_s=1.0,
            max_instances=100,
            epsilon=epsilon,
        )

        assert capacity == expected_capacity
        assert poisson.sf(capacity, demand_mean) <= epsilon
        assert poisson.sf(capacity - 1, demand_mean) > epsilon


def test_hand_computed_capacity_plan_and_invariants() -> None:
    """Two requests produce exact interval counts, latency, and cost totals."""
    cfg = SimConfig(
        duration_s=40.0,
        decision_interval_s=20.0,
        init_time_s=1.0,
        idle_timeout_s=300.0,
    )
    result = simulate(
        [Request(0, 0.0, 1.0), Request(1, 25.0, 1.0)],
        NoWarming(),
        cfg,
    )
    metrics = compute_metrics(result, cfg)

    assert len(result.intervals) == 2
    assert result.intervals[0].t_start == 0.0
    assert result.intervals[0].t_end == 20.0
    assert result.intervals[0].observed_requests == 1
    assert result.intervals[0].cold_starts == 1
    assert result.intervals[0].avg_latency_s == 2.0
    assert result.intervals[1].observed_requests == 1
    assert result.intervals[1].cold_starts == 0
    assert result.intervals[1].avg_latency_s == 1.0
    assert sum(item.cold_starts for item in result.intervals) == metrics["cold_start_count"]
    assert sum(item.observed_requests for item in result.intervals) == metrics["n_requests"]
    assert math.isclose(
        sum(item.interval_cost for item in result.intervals),
        metrics["total_cost"],
        abs_tol=1e-6,
    )


def test_request_at_duration_boundary_is_in_last_interval() -> None:
    """The horizon endpoint is attributed to the final interval, not lost."""
    cfg = SimConfig(
        duration_s=40.0,
        decision_interval_s=20.0,
        init_time_s=1.0,
        idle_timeout_s=60.0,
    )
    result = simulate(
        [Request(0, 39.999, 1.0), Request(1, 40.0, 1.0)],
        NoWarming(),
        cfg,
    )
    metrics = compute_metrics(result, cfg)

    assert sum(item.observed_requests for item in result.intervals) == metrics["n_requests"]
    assert sum(item.cold_starts for item in result.intervals) == metrics["cold_start_count"]
    assert result.intervals[-1].observed_requests == 2
    assert math.isclose(
        sum(item.interval_cost for item in result.intervals),
        metrics["total_cost"],
        abs_tol=1e-6,
    )


def test_api_capacity_plan_and_csv_export() -> None:
    """Run responses contain full plans and CSV has the documented columns."""
    client = TestClient(app)
    payload = {
        "scenario": "moderate",
        "policy": "no_warming",
        "duration_s": 600.0,
        "seed": 0,
    }
    response = client.post("/run", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert len(body["capacity_plan"]) == 30
    assert body["summary"]["total_cold_starts"] >= 0
    assert body["plan_resolution_s"] == 20.0

    exported = client.post("/plan/export", json=payload)
    assert exported.status_code == 200
    rows = list(csv.DictReader(io.StringIO(exported.text)))
    assert len(rows) == 30
    assert list(rows[0]) == [
        "time_start_s", "time_end_s", "observed_requests", "predicted_requests",
        "recommended_warm_instances", "ready_instances", "cold_starts",
        "avg_latency_s", "p95_latency_s", "dropped_requests",
        "estimated_cost_units", "shortfall_instances",
    ]
