"""Select reproducible workload strata from Azure Functions Trace 2019.

Run ``python -m models.training.select_functions`` after extracting the public
dataset under ``data/azure``. The output manifest is committed separately;
the dataset itself is ignored by git.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from backend.warmlambda.core.real_traces import (
    DEFAULT_DATA_DIR,
    FunctionId,
    discover_invocation_files,
    iter_invocation_rows,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "models" / "training" / "selected_functions.json"
STRATA = ("steady", "diurnal", "bursty_sparse", "high_volume")


def _correlation(
    pair_count: int,
    sum_x: float,
    sum_y: float,
    sum_x2: float,
    sum_y2: float,
    sum_xy: float,
) -> float:
    if pair_count < 2:
        return 0.0
    covariance = sum_xy - sum_x * sum_y / pair_count
    variance_x = sum_x2 - sum_x * sum_x / pair_count
    variance_y = sum_y2 - sum_y * sum_y / pair_count
    denominator = math.sqrt(max(0.0, variance_x) * max(0.0, variance_y))
    return covariance / denominator if denominator > 0 else 0.0


def compute_function_metrics(data_dir: Path = DEFAULT_DATA_DIR) -> dict[FunctionId, dict[str, float]]:
    """Calculate minute-rate CV, mean req/s, and lag-one-day hourly autocorrelation."""
    invocation_files = discover_invocation_files(data_dir)
    days = sorted(invocation_files)
    if days != list(range(1, 15)):
        raise ValueError("Function selection requires all 14 invocation day files (d01 through d14)")
    function_stats: dict[FunctionId, dict[str, float]] = {}
    previous_profiles: dict[FunctionId, np.ndarray] = {}

    for day in days:
        current_profiles: dict[FunctionId, np.ndarray] = {}
        for function_id, minute_counts in iter_invocation_rows(invocation_files[day]):
            stats = function_stats.setdefault(
                function_id,
            {"sum": 0.0, "sum_sq": 0.0,
                 "acf_n": 0.0, "acf_x": 0.0, "acf_y": 0.0,
                 "acf_x2": 0.0, "acf_y2": 0.0, "acf_xy": 0.0},
            )
            values = minute_counts.astype(np.float64, copy=False)
            stats["sum"] += float(values.sum())
            stats["sum_sq"] += float(np.dot(values, values))
            current_profiles[function_id] = values.reshape(24, 60).sum(axis=1)

        if previous_profiles:
            for function_id in previous_profiles.keys() | current_profiles.keys():
                previous = previous_profiles.get(function_id)
                current = current_profiles.get(function_id)
                if previous is None:
                    previous = np.zeros(24, dtype=np.float64)
                if current is None:
                    current = np.zeros(24, dtype=np.float64)
                stats = function_stats[function_id]
                stats["acf_n"] += 24.0
                stats["acf_x"] += float(previous.sum())
                stats["acf_y"] += float(current.sum())
                stats["acf_x2"] += float(np.dot(previous, previous))
                stats["acf_y2"] += float(np.dot(current, current))
                stats["acf_xy"] += float(np.dot(previous, current))
        previous_profiles = current_profiles

    samples_per_function = 14 * 1440
    metrics: dict[FunctionId, dict[str, float]] = {}
    for function_id, stats in function_stats.items():
        mean_per_minute = stats["sum"] / samples_per_function
        variance = max(0.0, stats["sum_sq"] / samples_per_function - mean_per_minute**2)
        cv = math.sqrt(variance) / mean_per_minute if mean_per_minute else 0.0
        metrics[function_id] = {
            "mean_rate_rps": stats["sum"] / (14 * 24 * 60 * 60),
            "coefficient_of_variation": cv,
            "daily_autocorrelation": _correlation(
                int(stats["acf_n"]), stats["acf_x"], stats["acf_y"],
                stats["acf_x2"], stats["acf_y2"], stats["acf_xy"],
            ),
        }
    return metrics


def select_stratified_functions(
    metrics: dict[FunctionId, dict[str, float]],
    per_stratum: int = 5,
) -> dict[str, list[dict[str, object]]]:
    """Select disjoint strata using empirical quartiles and a top-decile volume cut."""
    if per_stratum < 1:
        raise ValueError("per_stratum must be at least 1")
    if not metrics:
        raise ValueError("No function metrics available for selection")

    candidates = sorted(metrics)
    cv_values = np.array([metrics[function_id]["coefficient_of_variation"] for function_id in candidates])
    mean_values = np.array([metrics[function_id]["mean_rate_rps"] for function_id in candidates])
    acf_values = np.array([metrics[function_id]["daily_autocorrelation"] for function_id in candidates])
    cv_low, cv_high = (float(value) for value in np.quantile(cv_values, [0.25, 0.75]))
    mean_low = float(np.quantile(mean_values, 0.25))
    high_volume_cut = float(np.quantile(mean_values, 0.90))
    acf_cut = max(0.5, float(np.quantile(acf_values, 0.75)))

    eligible = {
        "high_volume": sorted(
            (key for key in candidates if metrics[key]["mean_rate_rps"] >= high_volume_cut),
            key=lambda key: (-metrics[key]["mean_rate_rps"], key),
        ),
    }
    used = set(eligible["high_volume"])
    eligible["bursty_sparse"] = sorted(
        (
            key for key in candidates
            if key not in used
            and (
                metrics[key]["coefficient_of_variation"] >= cv_high
                or metrics[key]["mean_rate_rps"] <= mean_low
            )
        ),
        key=lambda key: (
            -max(
                metrics[key]["coefficient_of_variation"] / max(cv_high, 1e-12),
                mean_low / max(metrics[key]["mean_rate_rps"], 1e-12),
            ),
            key,
        ),
    )
    used.update(eligible["bursty_sparse"])
    eligible["diurnal"] = sorted(
        (
            key for key in candidates
            if key not in used and metrics[key]["daily_autocorrelation"] >= acf_cut
        ),
        key=lambda key: (-metrics[key]["daily_autocorrelation"], key),
    )
    used.update(eligible["diurnal"])
    eligible["steady"] = sorted(
        (
            key for key in candidates
            if key not in used
            and metrics[key]["coefficient_of_variation"] <= cv_low
            and metrics[key]["mean_rate_rps"] > mean_low
        ),
        key=lambda key: (
            metrics[key]["coefficient_of_variation"],
            -metrics[key]["mean_rate_rps"],
            key,
        ),
    )

    selected: dict[str, list[dict[str, object]]] = {}
    unavailable: dict[str, int] = {}
    for stratum in STRATA:
        choices = eligible[stratum][:per_stratum]
        if len(choices) < per_stratum:
            unavailable[stratum] = len(choices)
        selected[stratum] = [
            {
                "HashOwner": key[0],
                "HashApp": key[1],
                "HashFunction": key[2],
                **{name: round(metrics[key][name], 8) for name in (
                    "mean_rate_rps", "coefficient_of_variation", "daily_autocorrelation"
                )},
            }
            for key in choices
        ]
    if unavailable:
        raise ValueError(
            f"Could not fill {per_stratum} functions per stratum from this dataset; "
            f"available candidates: {unavailable}"
        )
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-stratum", type=int, default=5)
    args = parser.parse_args()

    try:
        metrics = compute_function_metrics(args.data_dir)
        selected = select_stratified_functions(metrics, per_stratum=args.per_stratum)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2

    manifest = {
        "dataset": "Azure Functions Trace 2019",
        "source": "Azure/AzurePublicDataset, dataset-functions-2019",
        "day_files": 14,
        "criteria": {
            "steady": "minute-count CV at or below the 25th percentile; mean above the 25th percentile",
            "diurnal": "lag-one-day Pearson autocorrelation >= max(0.5, 75th percentile), "
                       "computed over corresponding hourly totals",
            "bursty_sparse": "minute-count CV at or above the 75th percentile OR "
                             "mean rate at or below the 25th percentile",
            "high_volume": "mean invocation rate at or above the 90th percentile",
            "priority": ["high_volume", "bursty_sparse", "diurnal", "steady"],
            "tie_break": "function IDs in lexical order",
        },
        "functions_per_stratum": args.per_stratum,
        "selected": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {sum(map(len, selected.values()))} function IDs to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
