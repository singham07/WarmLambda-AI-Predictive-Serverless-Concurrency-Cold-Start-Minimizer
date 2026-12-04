"""Streaming data preparation and scoring for Azure trace forecaster experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import poisson

from backend.warmlambda.core.real_traces import (
    FUNCTION_ID_FIELDS,
    discover_invocation_files,
    iter_invocation_rows,
)


FunctionId = tuple[str, str, str]
DAYS_PER_TRACE = 14
MINUTES_PER_DAY = 1440
WINDOW_S = 60.0
TRAIN_DAYS = (1, 8)
VALIDATION_DAYS = (9, 11)
TEST_DAYS = (12, 14)
LAG_COUNT = 60
ROLLING_WIDTHS = (5, 15, 60)
QUANTILES = (0.50, 0.90, 0.95)
ABLATIONS = {
    "lags_only": LAG_COUNT,
    "lags_rolling": LAG_COUNT + 3 * len(ROLLING_WIDTHS),
    "lags_rolling_calendar": LAG_COUNT + 3 * len(ROLLING_WIDTHS) + 2,
}


def _function_key(function_id: FunctionId) -> str:
    return json.dumps(function_id, separators=(",", ":"))


def load_function_ids(manifest_path: Path) -> list[FunctionId]:
    """Read unique function IDs from the committed stratified manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = manifest.get("selected", {})
    ids: set[FunctionId] = set()
    for entries in selected.values():
        for entry in entries:
            ids.add(tuple(str(entry[field]) for field in FUNCTION_ID_FIELDS))
    if len(ids) < 3:
        raise ValueError("The function manifest must contain at least three unique functions")
    return sorted(ids)


def split_function_ids(
    function_ids: list[FunctionId],
    seed: int,
) -> dict[str, list[FunctionId]]:
    """Create deterministic, disjoint 60/20/20 function groups."""
    if len(set(function_ids)) < 3:
        raise ValueError("At least three unique function IDs are required for grouped splits")
    ordered = sorted(
        set(function_ids),
        key=lambda function_id: hashlib.sha256(
            f"{seed}:{_function_key(function_id)}".encode("utf-8")
        ).digest(),
    )
    train_count = max(1, round(0.6 * len(ordered)))
    validation_count = max(1, round(0.2 * len(ordered)))
    if train_count + validation_count >= len(ordered):
        train_count = len(ordered) - 2
        validation_count = 1
    return {
        "train": ordered[:train_count],
        "validation": ordered[train_count:train_count + validation_count],
        "test": ordered[train_count + validation_count:],
    }


def load_trace_counts(
    data_dir: Path,
    function_ids: list[FunctionId],
) -> tuple[dict[FunctionId, np.ndarray], str]:
    """Read selected functions day-by-day and return a canonical selected-data hash."""
    files = discover_invocation_files(data_dir)
    missing_days = [day for day in range(1, DAYS_PER_TRACE + 1) if day not in files]
    if missing_days:
        raise FileNotFoundError(
            f"Real-trace evaluation requires invocation CSVs for days 01-14; "
            f"missing day(s) {missing_days} under {data_dir}."
        )

    selected = set(function_ids)
    counts_by_function = {
        function_id: np.zeros(DAYS_PER_TRACE * MINUTES_PER_DAY, dtype=np.int64)
        for function_id in function_ids
    }
    found: set[FunctionId] = set()
    digest = hashlib.sha256()
    digest.update(b"Azure Functions Trace 2019 selected minute counts v1\0")

    for day in range(1, DAYS_PER_TRACE + 1):
        found_today: dict[FunctionId, np.ndarray] = {}
        for function_id, counts in iter_invocation_rows(files[day], selected):
            if function_id in selected:
                found_today[function_id] = counts
                found.add(function_id)

        start = (day - 1) * MINUTES_PER_DAY
        end = start + MINUTES_PER_DAY
        for function_id in sorted(function_ids):
            daily_counts = found_today.get(function_id)
            if daily_counts is None:
                daily_counts = np.zeros(MINUTES_PER_DAY, dtype=np.int64)
            counts_by_function[function_id][start:end] = daily_counts
            digest.update(day.to_bytes(2, "little"))
            digest.update(_function_key(function_id).encode("utf-8"))
            digest.update(np.asarray(daily_counts, dtype="<i8").tobytes())

    missing_functions = sorted(selected - found)
    if missing_functions:
        raise KeyError(f"Manifest functions were not found in days 01-14: {missing_functions[:3]}")
    return counts_by_function, digest.hexdigest()


def feature_names(k: int = LAG_COUNT) -> list[str]:
    """List the lag, rolling-statistic, and calendar feature columns."""
    names = [f"lag_{lag}" for lag in range(k, 0, -1)]
    for width in ROLLING_WIDTHS:
        names.extend(
            (
                f"rolling_{width}_mean",
                f"rolling_{width}_std",
                f"rolling_{width}_max",
            )
        )
    names.extend(("hour_of_day_sin", "hour_of_day_cos"))
    return names


def feature_rows(
    counts: np.ndarray,
    indices: np.ndarray,
    window_s: float = WINDOW_S,
    k: int = LAG_COUNT,
) -> tuple[np.ndarray, np.ndarray]:
    """Build features for target indices using strictly earlier observations."""
    values = np.asarray(counts, dtype=np.float32)
    indices = np.asarray(indices, dtype=np.int64)
    if window_s <= 0 or k <= 0:
        raise ValueError("window_s and k must be positive")
    if np.any(indices < 0) or np.any(indices >= len(values)):
        raise ValueError("feature indices must fall within the count series")

    features = np.empty(
        (len(indices), k + 3 * len(ROLLING_WIDTHS) + 2),
        dtype=np.float32,
    )
    lag_windows = sliding_window_view(np.pad(values, (k, 0)), k)[:len(values)]
    features[:, :k] = lag_windows[indices]
    column = k
    for width in ROLLING_WIDTHS:
        windows = sliding_window_view(np.pad(values, (width, 0)), width)[:len(values)]
        selected = windows[indices]
        features[:, column] = selected.mean(axis=1)
        features[:, column + 1] = selected.std(axis=1)
        features[:, column + 2] = selected.max(axis=1)
        column += 3

    minute_of_day = indices % MINUTES_PER_DAY
    angle = 2.0 * np.pi * minute_of_day / MINUTES_PER_DAY
    features[:, column] = np.sin(angle)
    features[:, column + 1] = np.cos(angle)
    targets = values[indices] / window_s
    return features, targets.astype(np.float32, copy=False)


def materialize_split(
    counts_by_function: dict[FunctionId, np.ndarray],
    function_ids: list[FunctionId],
    day_range: tuple[int, int],
    split_name: str,
    output_dir: Path,
    chunk_rows: int = 16_384,
) -> tuple[np.memmap, np.memmap]:
    """Write a split's design matrix and labels in bounded chunks to ``.npy`` maps."""
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be at least 1")
    first_day, last_day = day_range
    if not 1 <= first_day <= last_day <= DAYS_PER_TRACE:
        raise ValueError(f"invalid day range {day_range!r}")

    output_dir.mkdir(parents=True, exist_ok=True)
    start_index = (first_day - 1) * MINUTES_PER_DAY
    end_index = last_day * MINUTES_PER_DAY
    rows_per_function = end_index - start_index
    total_rows = rows_per_function * len(function_ids)
    if total_rows == 0:
        raise ValueError(f"The {split_name} split contains no functions")

    x_path = output_dir / f"{split_name}_X.npy"
    y_path = output_dir / f"{split_name}_y.npy"
    width = len(feature_names())
    x_map = np.lib.format.open_memmap(
        x_path, mode="w+", dtype=np.float32, shape=(total_rows, width)
    )
    y_map = np.lib.format.open_memmap(
        y_path, mode="w+", dtype=np.float32, shape=(total_rows,)
    )

    row_offset = 0
    for function_id in function_ids:
        counts = counts_by_function[function_id]
        for chunk_start in range(start_index, end_index, chunk_rows):
            chunk_end = min(chunk_start + chunk_rows, end_index)
            indices = np.arange(chunk_start, chunk_end, dtype=np.int64)
            x_chunk, y_chunk = feature_rows(counts, indices)
            chunk_size = len(indices)
            x_map[row_offset:row_offset + chunk_size] = x_chunk
            y_map[row_offset:row_offset + chunk_size] = y_chunk
            row_offset += chunk_size

    x_map.flush()
    y_map.flush()
    del x_map, y_map
    return np.load(x_path, mmap_mode="r"), np.load(y_path, mmap_mode="r")


def learn_seasonal_period(
    counts: np.ndarray,
    end_index: int,
    max_period: int = 2 * MINUTES_PER_DAY,
) -> int:
    """Choose the strongest positive autocorrelation lag using past counts only."""
    history = np.asarray(counts[:end_index], dtype=np.float64)
    if len(history) < 4 or float(history.std()) <= 1e-12:
        return 1
    max_lag = min(max_period, len(history) // 2)
    if max_lag < 2:
        return 1
    centered = history - history.mean()
    fft_size = 1 << (2 * len(centered) - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=fft_size)
    autocorrelation = np.fft.irfft(spectrum * spectrum.conjugate(), n=fft_size)
    if autocorrelation[0] <= 0:
        return 1
    correlations = autocorrelation[1:max_lag + 1] / autocorrelation[0]
    best_index = int(np.argmax(correlations))
    if correlations[best_index] < 0.1:
        return 1
    return best_index + 1


def _ewma_rates(counts: np.ndarray, window_s: float, alpha: float = 0.4) -> np.ndarray:
    rates = np.asarray(counts, dtype=np.float64) / window_s
    forecasts = np.zeros(len(rates), dtype=np.float64)
    level = 0.0
    for index, rate in enumerate(rates):
        forecasts[index] = level
        level = alpha * rate + (1.0 - alpha) * level
    return forecasts


def _poisson_quantile_rates(mean_rate: np.ndarray, window_s: float) -> dict[int, np.ndarray]:
    return {
        int(quantile * 100): np.asarray(
            poisson.ppf(quantile, np.maximum(mean_rate, 0.0) * window_s)
            / window_s,
            dtype=np.float64,
        )
        for quantile in QUANTILES
    }


def _baseline_forecasts(
    counts: np.ndarray,
    indices: np.ndarray,
    window_s: float,
    learned_period: int,
) -> dict[str, tuple[np.ndarray, dict[int, np.ndarray]]]:
    rates = np.asarray(counts, dtype=np.float64) / window_s
    persistence = np.zeros(len(indices), dtype=np.float64)
    seasonal_naive = np.zeros(len(indices), dtype=np.float64)
    seasonal_profile = np.zeros(len(indices), dtype=np.float64)
    ewma = _ewma_rates(counts, window_s)

    for offset, index in enumerate(indices):
        last_rate = rates[index - 1] if index > 0 else 0.0
        persistence[offset] = last_rate
        seasonal_naive[offset] = (
            rates[index - learned_period]
            if index >= learned_period else last_rate
        )
        previous_days = np.arange(index % MINUTES_PER_DAY, index, MINUTES_PER_DAY)
        seasonal_profile[offset] = (
            float(rates[previous_days].mean()) if len(previous_days) else last_rate
        )

    result: dict[str, tuple[np.ndarray, dict[int, np.ndarray]]] = {}
    for name, point in (
        ("persistence", persistence),
        ("ewma", ewma[indices]),
        ("seasonal_naive", seasonal_naive),
        ("seasonal_profile", seasonal_profile),
    ):
        result[name] = (point, _poisson_quantile_rates(point, window_s))
    return result


def _metric_row(
    split: str,
    name: str,
    actual: np.ndarray,
    point: np.ndarray,
    quantile_predictions: dict[int, np.ndarray],
    burst_actual: np.ndarray,
    burst_point: np.ndarray,
    function_count: int,
    window_s: float,
    learned_periods: list[int],
) -> dict[str, Any]:
    error = point - actual
    absolute_error = np.abs(error)
    denominator = np.abs(point) + np.abs(actual)
    smape_terms = np.divide(
        2.0 * absolute_error,
        denominator,
        out=np.zeros_like(absolute_error),
        where=denominator > 0,
    )
    noise_floor = float(np.sqrt(np.maximum(actual, 0.0) / window_s).mean())
    row: dict[str, Any] = {
        "split": split,
        "forecaster": name,
        "n_functions": function_count,
        "n_windows": len(actual),
        "mae": float(absolute_error.mean()),
        "smape": float(smape_terms.mean()),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "poisson_noise_floor_rate": noise_floor,
        "mae_over_poisson_noise_floor": (
            float(absolute_error.mean() / noise_floor) if noise_floor > 0 else None
        ),
        "burst_windows": len(burst_actual),
        "burst_mae": (
            float(np.abs(burst_point - burst_actual).mean()) if len(burst_actual) else None
        ),
        "burst_rmse": (
            float(np.sqrt(np.mean(np.square(burst_point - burst_actual))))
            if len(burst_actual) else None
        ),
        "seasonal_period_median_minutes": (
            float(np.median(learned_periods)) if name == "seasonal_naive" else None
        ),
    }
    for quantile in (50, 90, 95):
        predicted = quantile_predictions.get(quantile)
        if predicted is None:
            row[f"pinball_q{quantile}"] = None
            row[f"coverage_q{quantile}"] = None
            continue
        difference = actual - predicted
        q = quantile / 100.0
        row[f"pinball_q{quantile}"] = float(
            np.maximum(q * difference, (q - 1.0) * difference).mean()
        )
        row[f"coverage_q{quantile}"] = float(np.mean(actual <= predicted))
    coverage_q90 = row["coverage_q90"]
    row["q90_miscalibrated"] = (
        abs(coverage_q90 - 0.9) > 0.05 if coverage_q90 is not None else None
    )
    return row


def evaluate_split(
    counts_by_function: dict[FunctionId, np.ndarray],
    function_ids: list[FunctionId],
    day_range: tuple[int, int],
    split_name: str,
    models: dict[str, Any],
    window_s: float = WINDOW_S,
) -> list[dict[str, Any]]:
    """Walk forward across a time split and score statistical and HGB models."""
    first_day, last_day = day_range
    start_index = (first_day - 1) * MINUTES_PER_DAY
    end_index = last_day * MINUTES_PER_DAY
    methods = (
        "persistence", "ewma", "seasonal_naive", "seasonal_profile",
        "hgb_lags", "hgb_lags_rolling", "hgb",
    )
    actual_parts: list[np.ndarray] = []
    point_parts = {name: [] for name in methods}
    quantile_parts: dict[str, dict[int, list[np.ndarray]]] = {
        name: {50: [], 90: [], 95: []} for name in methods
    }
    burst_actual_parts: list[np.ndarray] = []
    burst_point_parts = {name: [] for name in methods}
    learned_periods: list[int] = []
    all_indices = np.arange(start_index, end_index, dtype=np.int64)

    for function_id in function_ids:
        counts = counts_by_function[function_id]
        learned_period = learn_seasonal_period(counts, start_index)
        learned_periods.append(learned_period)
        actual = np.asarray(counts[all_indices], dtype=np.float64) / window_s
        actual_parts.append(actual)
        baseline = _baseline_forecasts(counts, all_indices, window_s, learned_period)
        for name, (point, quantiles) in baseline.items():
            point_parts[name].append(point)
            for q, values in quantiles.items():
                quantile_parts[name][q].append(values)

        feature_matrix, _ = feature_rows(counts, all_indices, window_s)
        hgb_specs = (
            ("hgb_lags", "lags_q50", ABLATIONS["lags_only"]),
            ("hgb_lags_rolling", "lags_rolling_q50", ABLATIONS["lags_rolling"]),
            ("hgb", "full_q50", ABLATIONS["lags_rolling_calendar"]),
        )
        for name, model_key, feature_count in hgb_specs:
            prediction = np.maximum(
                0.0, np.asarray(models[model_key].predict(feature_matrix[:, :feature_count]))
            )
            point_parts[name].append(prediction)
            quantile_parts[name][50].append(prediction)
        for q, model_key in ((90, "full_q90"), (95, "full_q95")):
            prediction = np.maximum(
                0.0,
                np.asarray(
                    models[model_key].predict(
                        feature_matrix[:, :ABLATIONS["lags_rolling_calendar"]]
                    )
                ),
            )
            quantile_parts["hgb"][q].append(prediction)

        positive = actual[actual > 0]
        if len(positive):
            threshold = float(np.quantile(positive, 0.9))
            burst_mask = actual >= threshold
        else:
            burst_mask = np.zeros(len(actual), dtype=bool)
        burst_actual_parts.append(actual[burst_mask])
        for name in methods:
            burst_point_parts[name].append(
                point_parts[name][-1][burst_mask]
            )

    actual_all = np.concatenate(actual_parts)
    burst_actual_all = np.concatenate(burst_actual_parts)
    rows: list[dict[str, Any]] = []
    for name in methods:
        point = np.concatenate(point_parts[name])
        q_predictions = {
            q: np.concatenate(parts)
            for q, parts in quantile_parts[name].items()
            if parts
        }
        burst_point = np.concatenate(burst_point_parts[name])
        rows.append(
            _metric_row(
                split=split_name,
                name=name,
                actual=actual_all,
                point=point,
                quantile_predictions=q_predictions,
                burst_actual=burst_actual_all,
                burst_point=burst_point,
                function_count=len(function_ids),
                window_s=window_s,
                learned_periods=learned_periods,
            )
        )
    return rows


def permutation_importance(
    model: Any,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    names: list[str],
    seed: int,
    max_rows: int = 2_000,
) -> list[dict[str, Any]]:
    """Estimate validation MAE increase after independently shuffling columns."""
    if len(y_validation) == 0:
        return []
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(y_validation), size=min(max_rows, len(y_validation)), replace=False)
    x_sample = np.asarray(x_validation[selected], dtype=np.float32).copy()
    y_sample = np.asarray(y_validation[selected], dtype=np.float32)
    baseline = float(np.mean(np.abs(model.predict(x_sample) - y_sample)))
    rows = []
    for column, name in enumerate(names):
        permuted = x_sample.copy()
        permuted[:, column] = permuted[rng.permutation(len(permuted)), column]
        increase = float(np.mean(np.abs(model.predict(permuted) - y_sample)) - baseline)
        rows.append({"feature": name, "permutation_mae_increase": increase})
    return sorted(rows, key=lambda row: row["permutation_mae_increase"], reverse=True)


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a uniform CSV, preserving missing metric values as empty cells."""
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def functions_as_json(function_ids: list[FunctionId]) -> list[list[str]]:
    return [list(function_id) for function_id in function_ids]


def version_metadata() -> dict[str, str]:
    from importlib import metadata
    import platform

    result = {"python": platform.python_version()}
    for package in ("numpy", "scipy", "scikit-learn", "joblib"):
        try:
            result[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            result[package] = "not installed"
    return result
