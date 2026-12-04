from __future__ import annotations

import sys

from experiments import run_all


def test_synthetic_run_all_is_seeded_and_orders_experiments(monkeypatch) -> None:
    calls = []

    def record(module, arguments=None, *, env):
        calls.append((module, arguments or [], env["PYTHONHASHSEED"]))

    monkeypatch.setattr(run_all, "_run_module", record)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_all", "--synthetic-only", "--seeds", "7"],
    )

    assert run_all.main() == 0
    assert [module for module, _, _ in calls] == [
        "experiments.preview_traffic",
        "experiments.run_baselines",
        "experiments.diagnose",
        "experiments.run_ablation",
        "experiments.run_forecast_policy",
        "experiments.run_realistic",
        "experiments.run_benchmark_v2",
    ]
    assert all(seed == "0" for _, _, seed in calls)
    assert calls[-1][1][-3:] == ["--seeds", "7", "--synthetic-only"]


def test_full_reproduction_explains_missing_trace_data(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_all", "--data-dir", str(tmp_path)],
    )

    assert run_all.main() == 2
    assert "Install all 14 Azure invocation CSV files" in capsys.readouterr().err
