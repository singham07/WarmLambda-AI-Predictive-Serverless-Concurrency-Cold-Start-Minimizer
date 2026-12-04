"""
tests.test_api
==============
Integration tests for the WarmLambda AI FastAPI backend using TestClient.
"""

from __future__ import annotations

import csv
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.api.main import app
from backend.api.schemas import DISCLAIMER, VALID_SCENARIOS
from backend.warmlambda.core import forecaster_registry
from backend.warmlambda.core.real_traces import DEFAULT_DATA_DIR
from backend.warmlambda.core.traffic import Request
from backend.api.services import get_benchmark_summary
from experiments.summarize_benchmark_v2 import build_benchmark_summary_payload

client = TestClient(app)


def test_health() -> None:
    """GET /health returns 200, status ok, readiness checks, and disclaimer."""
    response = client.get("/health")
    assert response.status_code == 200
    assert "X-Request-ID" in response.headers
    data = response.json()
    assert data["status"] == "ok"
    assert data["disclaimer"] == DISCLAIMER
    assert data["simulated"] is True
    assert isinstance(data["checks"], dict)
    assert "static_ui" in data["checks"]
    assert "default_model" in data["checks"]
    assert "results_summary" in data["checks"]


def test_scenarios() -> None:
    """GET /scenarios returns every valid scenario description."""
    response = client.get("/scenarios")
    assert response.status_code == 200
    data = response.json()
    assert "scenarios" in data
    assert data["disclaimer"] == DISCLAIMER
    assert data["simulated"] is True

    scenario_names = {s["name"] for s in data["scenarios"]}
    assert scenario_names == VALID_SCENARIOS
    for s in data["scenarios"]:
        assert len(s["description"]) > 5


def test_policies() -> None:
    """GET /policies returns available policies and descriptions."""
    response = client.get("/policies")
    assert response.status_code == 200
    data = response.json()
    assert "policies" in data
    assert data["disclaimer"] == DISCLAIMER
    assert data["simulated"] is True

    policy_names = {p["name"] for p in data["policies"]}
    expected = {
        "no_warming",
        "fixed",
        "reactive",
        "target_tracking",
        "scheduled",
        "hybrid_histogram",
        "wl_forecast_only",
        "wl_correction_only",
        "wl_full",
        "wl_littles_law",
        "wl_quantile_forecast_only",
        "wl_quantile_full",
        "oracle",
    }
    assert expected.issubset(policy_names)


@pytest.mark.parametrize(
    "policy",
    [
        "no_warming",
        "fixed",
        "reactive",
        "target_tracking",
        "scheduled",
        "hybrid_histogram",
        "wl_forecast_only",
        "wl_correction_only",
        "wl_full",
        "wl_littles_law",
        "wl_quantile_forecast_only",
        "wl_quantile_full",
        "oracle",
    ],
)
def test_run_per_policy(policy: str) -> None:
    """POST /run works for each policy and returns valid downsampled intervals."""
    payload = {
        "scenario": "moderate",
        "policy": policy,
        "fixed_n": 3,
        "headroom": 0.5,
        "seed": 42,
        "duration_s": 100.0,
        "allow_short_runs": True,
    }
    response = client.post("/run", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["disclaimer"] == DISCLAIMER
    assert "config" in data
    assert data["assumption_set"]["label"] == "SIMULATED"
    assert data["assumption_set"]["trace_source"] == "synthetic scenario"
    assert "metrics" in data
    assert "intervals" in data
    if policy in {
        "wl_forecast_only",
        "wl_full",
        "wl_correction_only",
        "wl_littles_law",
        "wl_quantile_forecast_only",
        "wl_quantile_full",
    }:
        assert data["config"]["active_forecaster"] == "hgb_q90"
        assert data["assumption_set"]["active_forecaster"] == "hgb_q90"
        assert data["summary"]["forecast_q90_windows"] > 0
        assert 0.0 <= data["summary"]["forecast_q90_coverage"] <= 1.0
        assert any(
            point["predicted_q90_requests"] is not None
            for point in data["capacity_plan"]
        )

    # Check metrics keys
    metrics = data["metrics"]
    assert "n_requests" in metrics
    assert "cold_start_rate" in metrics
    assert metrics["n_requests"] > 0

    # Downsampling constraint: at most 500 points
    intervals = data["intervals"]
    assert len(intervals) <= 500
    if len(intervals) > 0:
        first = intervals[0]
        assert "t" in first
        assert "target" in first
        assert "ready" in first
        assert "busy" in first
        assert "queue_length" in first
        assert "arrivals_in_window" in first


def test_bad_scenario_422() -> None:
    """POST /run returns 422 Unprocessable Entity for invalid scenario."""
    payload = {
        "scenario": "non_existent_scenario",
        "policy": "no_warming",
    }
    response = client.post("/run", json=payload)
    assert response.status_code == 422


def test_bad_headroom_422() -> None:
    """POST /run returns 422 for negative headroom."""
    payload = {
        "scenario": "moderate",
        "policy": "wl_full",
        "headroom": -1.0,
    }
    response = client.post("/run", json=payload)
    assert response.status_code == 422


def test_short_run_requires_opt_in() -> None:
    """Durations below 600 seconds require an explicit diagnostic opt-in."""
    response = client.post(
        "/run",
        json={"scenario": "moderate", "policy": "no_warming", "duration_s": 100.0},
    )
    assert response.status_code == 422
    assert "allow_short_runs=true" in response.json()["detail"][0]["msg"]


def test_short_run_opt_in_is_accepted() -> None:
    """The opt-in allows focused short diagnostic simulations."""
    response = client.post(
        "/run",
        json={
            "scenario": "moderate",
            "policy": "no_warming",
            "duration_s": 100.0,
            "allow_short_runs": True,
        },
    )
    assert response.status_code == 200


def test_api_default_duration_is_one_hour() -> None:
    """Omitting duration_s uses the standard 3600-second simulation window."""
    response = client.post(
        "/run",
        json={"scenario": "moderate", "policy": "no_warming"},
    )
    assert response.status_code == 200
    assert response.json()["config"]["duration_s"] == 3600.0


def test_api_accepts_configurable_decision_interval_and_epsilon() -> None:
    response = client.post(
        "/run",
        json={
            "scenario": "moderate",
            "policy": "wl_quantile_forecast_only",
            "duration_s": 100.0,
            "allow_short_runs": True,
            "decision_interval_s": 5.0,
            "epsilon": 0.1,
        },
    )
    assert response.status_code == 200
    config = response.json()["config"]
    assert config["decision_interval_s"] == 5.0
    assert config["lead_time_s"] == 6.0


def test_api_schema_rejects_unknown_forecaster() -> None:
    response = client.post(
        "/run",
        json={
            "scenario": "moderate",
            "policy": "wl_full",
            "model": "not_registered",
        },
    )

    assert response.status_code == 422
    assert "Unknown forecaster" in response.json()["detail"][0]["msg"]


def test_missing_forecaster_artifact_returns_explicit_service_error(
    tmp_path, monkeypatch
) -> None:
    forecaster_registry.get_forecaster.cache_clear()
    monkeypatch.setattr(forecaster_registry, "MODEL_DIR", tmp_path)
    response = client.post(
        "/run",
        json={
            "scenario": "moderate",
            "policy": "wl_full",
            "model": "hgb_q90",
            "duration_s": 600.0,
        },
    )
    forecaster_registry.get_forecaster.cache_clear()

    assert response.status_code == 503
    assert "Run `python -m experiments.train_forecasters` first" in response.json()["detail"]


def test_compare_identical_traffic_totals() -> None:
    """POST /compare benchmarks policies on identical traffic."""
    policies = ["no_warming", "fixed", "reactive", "wl_full"]
    payload = {
        "scenario": "moderate",
        "policies": policies,
        "fixed_n": 4,
        "headroom": 0.5,
        "seed": 42,
        "duration_s": 100.0,
        "allow_short_runs": True,
    }
    response = client.post("/compare", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["scenario"] == "moderate"
    assert data["seed"] == 42
    assert data["disclaimer"] == DISCLAIMER
    assert data["simulated"] is True
    assert "results" in data

    results = data["results"]
    assert set(results.keys()) == set(policies)
    assert results["wl_full"]["assumption_set"]["seed"] == 42
    assert results["wl_full"]["assumption_set"]["trace_metadata"] == {
        "scenario": "moderate",
    }

    # All policies must be evaluated on the EXACT same traffic total
    request_counts = [results[pol]["metrics"]["n_requests"] for pol in policies]
    assert len(set(request_counts)) == 1, f"Expected identical traffic totals, got {request_counts}"

    # Verify total arrivals sum across intervals is identical
    total_arrivals = [
        sum(pt["arrivals_in_window"] for pt in results[pol]["intervals"])
        for pol in policies
    ]
    assert len(set(total_arrivals)) == 1, f"Interval arrivals differ: {total_arrivals}"


def test_results_summary(tmp_path, monkeypatch) -> None:
    """GET /results/summary returns aggregated data or 404 when file is missing."""
    # Test existing file
    response = client.get("/results/summary")
    assert response.status_code in (200, 404)
    if response.status_code == 200:
        data = response.json()
        assert "summary" in data
        assert data["disclaimer"] == DISCLAIMER

    # Test missing file gives 404
    missing_file = tmp_path / "non_existent.csv"
    def missing_path(*args, **kwargs):
        _ = args, kwargs
        return missing_file

    monkeypatch.setattr("backend.api.services.Path", missing_path)
    response_404 = client.get("/results/summary")
    assert response_404.status_code == 404


def _benchmark_fixture_rows() -> list[dict[str, str]]:
    rows = []
    for seed, candidate_gap in ((0, 0.4), (1, 0.6)):
        for policy, gap, p99_gap, cold_starts, p99 in (
            ("no_warming", 0.0, 0.0, 10.0, 1.0),
            ("wl_full", candidate_gap, candidate_gap, 5.0, 0.5),
        ):
            rows.append({
                "seed": str(seed),
                "workload_id": "synthetic_moderate",
                "function_id": "",
                "scenario": "moderate",
                "policy": policy,
                "sweep_case_id": "reference",
                "init_time_s": "1.0",
                "idle_timeout_s": "10.0",
                "decision_interval_s": "10.0",
                "epsilon": "0.05",
                "headroom": "0.5",
                "cold_start_gap_closed": str(gap),
                "p99_latency_gap_closed": str(p99_gap),
                "cold_start_count": str(cold_starts),
                "p99_latency_s": str(p99),
                "cold_starts_avoided_per_extra_instance_second": "0.5",
            })
    return rows


def test_benchmark_summary_service_calculates_paired_gap_cis(tmp_path) -> None:
    rows = _benchmark_fixture_rows()
    csv_path = tmp_path / "benchmark_v2.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = get_benchmark_summary(csv_path)

    assert summary["n_resamples"] >= 10_000
    comparison = summary["comparisons"][0]
    assert comparison["scenario"] == "moderate"
    assert comparison["baseline"] == "no_warming"
    assert comparison["cold_start_gap_closed"]["estimate"] == pytest.approx(0.5)
    assert comparison["cold_start_gap_closed"]["n_clusters"] == 2
    assert comparison["cold_start_gap_closed_verdict"] == "win"


def test_benchmark_summary_endpoint_returns_gap_closed_confidence_intervals(monkeypatch) -> None:
    payload = build_benchmark_summary_payload(_benchmark_fixture_rows())
    monkeypatch.setattr("backend.api.main.get_benchmark_summary", lambda: payload)

    response = client.get("/api/benchmark/summary")

    assert response.status_code == 200
    data = response.json()
    assert data["simulated"] is True
    assert data["disclaimer"] == DISCLAIMER
    assert data["comparisons"][0]["cold_start_gap_closed"]["ci_low"] is not None
    assert data["comparisons"][0]["p99_latency_gap_closed"]["ci_high"] is not None


def test_real_trace_run_uses_requested_function_and_returns_assumptions(monkeypatch) -> None:
    captured = {}

    def fake_generate_trace(function_id, day_range, seed, data_dir, minute_range):
        captured.update({
            "function_id": function_id,
            "day_range": day_range,
            "seed": seed,
            "minute_range": minute_range,
            "data_dir": data_dir,
        })
        return [Request(0, 0.5, 0.2), Request(1, 20.5, 0.2)]

    def fake_discover_duration_files(data_dir):
        captured["duration_data_dir"] = data_dir
        return {3: Path("duration-day-03.csv")}

    def fake_load_duration_stats(duration_path, function_ids):
        captured["duration_path"] = duration_path
        return {next(iter(function_ids)): (0.4, 0.5)}

    monkeypatch.setattr("backend.api.services.generate_real_trace", fake_generate_trace)
    monkeypatch.setattr(
        "backend.api.services.discover_duration_files",
        fake_discover_duration_files,
    )
    monkeypatch.setattr(
        "backend.api.services.load_duration_stats",
        fake_load_duration_stats,
    )
    response = client.post(
        "/api/real-trace/run",
        json={
            "function_id": ["owner-hash", "app-hash", "function-hash"],
            "start_day": 3,
            "end_day": 3,
            "start_minute": 0,
            "end_minute": 1,
            "policies": ["no_warming", "wl_full"],
            "model": "ewma",
            "seed": 17,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["simulated"] is True
    assert data["scenario"] == "azure_functions_trace_2019"
    assert captured == {
        "function_id": ("owner-hash", "app-hash", "function-hash"),
        "day_range": (3, 3),
        "seed": 17,
        "minute_range": (0, 1),
        "data_dir": DEFAULT_DATA_DIR,
        "duration_data_dir": DEFAULT_DATA_DIR,
        "duration_path": Path("duration-day-03.csv"),
    }
    assert data["trace_metadata"]["request_count"] == 2
    assert data["results"]["wl_full"]["assumption_set"]["trace_source"] == "Azure Functions Trace 2019"
    assert data["results"]["wl_full"]["summary"]["forecast_q90_method"].startswith("Poisson q90")
    assert (
        data["results"]["wl_full"]["assumption_set"]["configuration"]["mean_exec_s"]
        == 0.4
    )


def test_real_trace_missing_dataset_returns_clear_service_error(monkeypatch) -> None:
    def missing_trace(*args, **kwargs):
        _ = args, kwargs
        raise FileNotFoundError("Azure Functions Trace 2019 CSV files were not found.")

    monkeypatch.setattr("backend.api.services.generate_real_trace", missing_trace)
    response = client.post(
        "/api/real-trace/run",
        json={
            "function_id": ["owner-hash", "app-hash", "function-hash"],
            "start_day": 1,
            "end_day": 1,
            "start_minute": 0,
            "end_minute": 1,
            "policies": ["no_warming"],
            "model": "ewma",
        },
    )

    assert response.status_code == 503
    assert "Azure Functions Trace 2019 CSV files were not found" in response.json()["detail"]


def test_real_trace_request_limits_total_window_to_one_day() -> None:
    response = client.post(
        "/api/real-trace/run",
        json={
            "function_id": ["owner-hash", "app-hash", "function-hash"],
            "start_day": 1,
            "end_day": 2,
            "start_minute": 0,
            "end_minute": 1440,
            "policies": ["no_warming"],
            "model": "ewma",
        },
    )

    assert response.status_code == 422
    assert "1,440 minutes" in response.text


@pytest.mark.parametrize("scenario", ["scheduled_bursts", "daily_cycle"])
def test_compare_realistic_scenarios(scenario: str) -> None:
    response = client.post(
        "/compare",
        json={
            "scenario": scenario,
            "policies": ["no_warming", "wl_full"],
            "idle_timeout_s": 10.0,
            "duration_s": 900.0,
            "allow_short_runs": True,
            "seed": 0,
        },
    )
    assert response.status_code == 200
    assert set(response.json()["results"]) == {"no_warming", "wl_full"}
    for policy_result in response.json()["results"].values():
        assert policy_result["capacity_plan"]


def test_missing_optional_dependency_returns_503(monkeypatch) -> None:
    def missing_tf(*_args, **_kwargs):
        raise RuntimeError(
            "GRUForecaster requires TensorFlow; install tensorflow-cpu to use it"
        )

    monkeypatch.setattr("backend.api.services.instantiate_policy", missing_tf)
    response = client.post(
        "/run",
        json={
            "scenario": "moderate",
            "policy": "wl_full",
            "model": "gru",
            "duration_s": 600.0,
        },
    )

    assert response.status_code == 503
    assert "GRUForecaster requires TensorFlow" in response.json()["detail"]


def test_unknown_route_returns_404() -> None:
    response = client.get("/this-route-does-not-exist")
    assert response.status_code == 404
    assert response.json()["detail"] == "Not Found"


def test_unhandled_exception_returns_500_with_request_id(monkeypatch) -> None:
    def boom(_req):
        raise ValueError("unexpected simulation failure")

    monkeypatch.setattr("backend.api.main.run_single_simulation", boom)
    safe_client = TestClient(app, raise_server_exceptions=False)
    response = safe_client.post(
        "/run",
        json={"scenario": "moderate", "policy": "no_warming"},
        headers={"X-Request-ID": "deploy-test-123"},
    )

    assert response.status_code == 500
    assert response.headers["X-Request-ID"] == "deploy-test-123"
    assert response.json() == {
        "detail": "Internal server error",
        "request_id": "deploy-test-123",
    }
