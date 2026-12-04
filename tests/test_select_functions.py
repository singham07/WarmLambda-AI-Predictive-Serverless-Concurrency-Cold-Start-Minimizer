from __future__ import annotations

from backend.warmlambda.core.real_traces import FunctionId
from experiments.select_functions import select_stratified_functions


def test_stratified_selection_uses_metrics_and_emits_distinct_ids() -> None:
    metrics: dict[FunctionId, dict[str, float]] = {}
    for index in range(25):
        metrics[("owner", "app", f"steady-{index:02d}")] = {
            "mean_rate_rps": 2.0 + index / 100,
            "coefficient_of_variation": 0.1,
            "daily_autocorrelation": 0.1,
        }
        metrics[("owner", "app", f"diurnal-{index:02d}")] = {
            "mean_rate_rps": 1.0 + index / 100,
            "coefficient_of_variation": 0.5,
            "daily_autocorrelation": 0.9,
        }
        metrics[("owner", "app", f"bursty-{index:02d}")] = {
            "mean_rate_rps": 0.001 + index / 100_000,
            "coefficient_of_variation": 2.5,
            "daily_autocorrelation": 0.1,
        }
        metrics[("owner", "app", f"volume-{index:02d}")] = {
            "mean_rate_rps": 100.0 + index,
            "coefficient_of_variation": 1.0,
            "daily_autocorrelation": 0.1,
        }

    selected = select_stratified_functions(metrics, per_stratum=5)

    assert selected == select_stratified_functions(metrics, per_stratum=5)
    assert set(selected) == {"steady", "diurnal", "bursty_sparse", "high_volume"}
    assert all(len(functions) == 5 for functions in selected.values())
    assert all(
        function["HashFunction"].startswith("steady-")
        for function in selected["steady"]
    )
    assert all(
        function["HashFunction"].startswith("diurnal-")
        for function in selected["diurnal"]
    )
    assert all(
        function["HashFunction"].startswith("bursty-")
        for function in selected["bursty_sparse"]
    )
    assert all(
        function["HashFunction"].startswith("volume-")
        for function in selected["high_volume"]
    )
