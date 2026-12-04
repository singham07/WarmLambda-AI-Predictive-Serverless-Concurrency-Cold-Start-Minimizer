"""Train quantile gradient-boosting models on grouped, time-split Azure traces."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import joblib
from sklearn.ensemble import HistGradientBoostingRegressor

from experiments.real_trace_forecasting import (
    ABLATIONS,
    TRAIN_DAYS,
    VALIDATION_DAYS,
    evaluate_split,
    feature_names,
    functions_as_json,
    load_function_ids,
    load_trace_counts,
    materialize_split,
    permutation_importance,
    split_function_ids,
    version_metadata,
    write_rows,
)
from backend.warmlambda.core.real_traces import DEFAULT_DATA_DIR


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "experiments" / "selected_functions.json"
DEFAULT_MODEL_DIR = ROOT / "models" / "real_trace"
DEFAULT_RESULTS_DIR = ROOT / "results"

MODEL_SPECS = (
    ("lags_q50", "hgb_lags_q50.joblib", "lags_only", 0.50),
    ("lags_rolling_q50", "hgb_lags_rolling_q50.joblib", "lags_rolling", 0.50),
    ("full_q50", "hgb_full_q50.joblib", "lags_rolling_calendar", 0.50),
    ("full_q90", "hgb_full_q90.joblib", "lags_rolling_calendar", 0.90),
    ("full_q95", "hgb_full_q95.joblib", "lags_rolling_calendar", 0.95),
)


def _new_estimator(quantile: float, seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        learning_rate=0.1,
        max_iter=100,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )


def train(
    data_dir: Path,
    manifest_path: Path,
    model_dir: Path,
    results_dir: Path,
    seed: int = 42,
    chunk_rows: int = 16_384,
) -> dict[str, Any]:
    """Train models, evaluate on validation functions, and persist artifacts."""
    started = time.perf_counter()
    function_ids = load_function_ids(manifest_path)
    function_groups = split_function_ids(function_ids, seed)
    overlap = (
        set(function_groups["train"]) & set(function_groups["validation"])
        | set(function_groups["train"]) & set(function_groups["test"])
        | set(function_groups["validation"]) & set(function_groups["test"])
    )
    if overlap:
        raise RuntimeError(f"Function groups overlap: {sorted(overlap)[:3]}")

    counts_by_function, data_hash = load_trace_counts(data_dir, function_ids)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_metadata: dict[str, dict[str, Any]] = {}

    with TemporaryDirectory(prefix="warmlambda-forecast-") as temp_name:
        temp_dir = Path(temp_name)
        x_train, y_train = materialize_split(
            counts_by_function,
            function_groups["train"],
            TRAIN_DAYS,
            "train",
            temp_dir,
            chunk_rows,
        )
        x_validation, y_validation = materialize_split(
            counts_by_function,
            function_groups["validation"],
            VALIDATION_DAYS,
            "validation",
            temp_dir,
            chunk_rows,
        )

        models: dict[str, HistGradientBoostingRegressor] = {}
        for key, filename, ablation, quantile in MODEL_SPECS:
            feature_count = ABLATIONS[ablation]
            estimator = _new_estimator(quantile, seed)
            estimator.fit(x_train[:, :feature_count], y_train)
            artifact = model_dir / filename
            joblib.dump(estimator, artifact)
            models[key] = estimator
            model_metadata[key] = {
                "filename": filename,
                "ablation": ablation,
                "quantile": quantile,
                "feature_count": feature_count,
            }
            print(
                f"[train_forecasters] {key}: rows={len(y_train):,}, "
                f"features={feature_count}, saved={artifact}"
            )

        validation_rows = evaluate_split(
            counts_by_function,
            function_groups["validation"],
            VALIDATION_DAYS,
            "validation",
            models,
        )
        validation_csv = results_dir / "forecast_validation_real.csv"
        write_rows(validation_csv, validation_rows)

        importance_rows = permutation_importance(
            models["full_q50"],
            x_validation[:, :ABLATIONS["lags_rolling_calendar"]],
            y_validation,
            feature_names(),
            seed=seed,
        )
        for row in importance_rows:
            row["model"] = "hgb_full_q50"
        importance_csv = results_dir / "forecast_feature_importance_real.csv"
        write_rows(importance_csv, importance_rows)
        train_rows = int(len(y_train))
        validation_rows_count = int(len(y_validation))
        del x_train, y_train, x_validation, y_validation

    metadata = {
        "schema_version": 1,
        "dataset": "Azure Functions Trace 2019",
        "data_hash": data_hash,
        "data_hash_scope": (
            "SHA-256 of selected function IDs and their canonical minute-count "
            "vectors for days 01-14"
        ),
        "window_s": 60.0,
        "minutes_per_day": 1440,
        "function_split_seed": seed,
        "function_groups": {
            name: functions_as_json(ids) for name, ids in function_groups.items()
        },
        "day_splits": {
            "train": list(TRAIN_DAYS),
            "validation": list(VALIDATION_DAYS),
            "test": [12, 14],
        },
        "rows": {
            "train": train_rows,
            "validation": validation_rows_count,
        },
        "features": feature_names(),
        "models": model_metadata,
        "validation_metrics_csv": str(validation_csv),
        "feature_importance_csv": str(importance_csv),
        "validation_metrics": validation_rows,
        "training_seconds": time.perf_counter() - started,
        "library_versions": version_metadata(),
    }
    metadata_path = model_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"[train_forecasters] function groups train/validation/test="
        f"{len(function_groups['train'])}/{len(function_groups['validation'])}/"
        f"{len(function_groups['test'])}; overlap=0"
    )
    print(f"[train_forecasters] data_hash={data_hash}")
    print(f"[train_forecasters] metadata={metadata_path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--function-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-rows", type=int, default=16_384)
    args = parser.parse_args()
    train(
        args.data_dir,
        args.function_manifest,
        args.model_dir,
        args.results_dir,
        seed=args.seed,
        chunk_rows=args.chunk_rows,
    )


if __name__ == "__main__":
    main()
