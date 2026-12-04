"""Evaluate real-trace statistical and ML forecasters with walk-forward splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib

from backend.warmlambda.core.real_traces import DEFAULT_DATA_DIR
from models.training.real_trace_forecasting import (
    TEST_DAYS,
    VALIDATION_DAYS,
    evaluate_split,
    functions_as_json,
    load_function_ids,
    load_trace_counts,
    split_function_ids,
    write_rows,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "models" / "training" / "selected_functions.json"
DEFAULT_MODEL_DIR = ROOT / "models" / "artifacts" / "real_trace"
DEFAULT_OUTPUT = ROOT / "models" / "results" / "forecast_eval_real.csv"


def evaluate(
    data_dir: Path,
    manifest_path: Path,
    model_dir: Path,
    output_path: Path,
) -> list[dict[str, Any]]:
    metadata_path = model_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Real-trace model metadata is missing at {metadata_path}. "
            "Run `python -m experiments.train_forecasters` first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 1:
        raise ValueError(f"Unsupported real-trace model metadata version in {metadata_path}")

    function_ids = load_function_ids(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected_by_stratum = manifest.get("selected", {})
    priority = manifest.get("criteria", {}).get(
        "priority", list(selected_by_stratum)
    )
    function_strata: dict[tuple[str, str, str], str] = {}
    for stratum in [*priority, *selected_by_stratum]:
        for entry in selected_by_stratum.get(stratum, []):
            function_id = tuple(str(entry[field]) for field in (
                "HashOwner", "HashApp", "HashFunction"
            ))
            function_strata.setdefault(function_id, stratum)

    function_groups = split_function_ids(function_ids, int(metadata["function_split_seed"]))
    expected_groups = {
        name: functions_as_json(ids) for name, ids in function_groups.items()
    }
    if metadata.get("function_groups") != expected_groups:
        raise ValueError(
            "The function manifest or split seed differs from the training run; "
            "use the original manifest and seed."
        )

    counts_by_function, data_hash = load_trace_counts(data_dir, function_ids)
    if data_hash != metadata.get("data_hash"):
        raise ValueError(
            "The selected Azure trace data hash differs from the training run; "
            "retrain the models before evaluation."
        )

    models: dict[str, Any] = {}
    for key, model_info in metadata["models"].items():
        model_path = model_dir / model_info["filename"]
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model artifact is missing: {model_path}. "
                "Run `python -m experiments.train_forecasters` first."
            )
        models[key] = joblib.load(model_path)

    rows = []
    for split_name, day_range in (
        ("validation", VALIDATION_DAYS),
        ("test", TEST_DAYS),
    ):
        split_functions = function_groups[split_name]
        groupings: list[tuple[str, str, list[tuple[str, str, str]]]] = [
            ("overall", "", split_functions)
        ]
        strata = sorted(
            {function_strata.get(function_id, "unclassified") for function_id in split_functions}
        )
        groupings.extend(
            (
                "stratum",
                stratum,
                [
                    function_id
                    for function_id in split_functions
                    if function_strata.get(function_id, "unclassified") == stratum
                ],
            )
            for stratum in strata
        )
        for scope, stratum, grouped_functions in groupings:
            split_rows = evaluate_split(
                counts_by_function,
                grouped_functions,
                day_range,
                split_name,
                models,
            )
            for row in split_rows:
                row["scope"] = scope
                row["stratum"] = stratum
                row["data_hash"] = data_hash
                row["day_start"] = day_range[0]
                row["day_end"] = day_range[1]
            rows.extend(split_rows)

    write_rows(output_path, rows)
    print(f"[eval_forecasters] Wrote {len(rows)} rows to {output_path}")
    print("split | forecaster | MAE | RMSE | MAE/noise floor | burst MAE | q90 coverage")
    for row in rows:
        if row["split"] != "test" or row["scope"] != "overall":
            continue
        coverage = row["coverage_q90"]
        coverage_text = "n/a" if coverage is None else f"{coverage:.3f}"
        print(
            f"{row['split']:4} | {row['forecaster']:22} | {row['mae']:.6f} | "
            f"{row['rmse']:.6f} | {row['mae_over_poisson_noise_floor']} | "
            f"{row['burst_mae']} | {coverage_text}"
            + (" MISCalibrated" if row["q90_miscalibrated"] else "")
        )

    test_metrics = {
        row["forecaster"]: row
        for row in rows
        if row["split"] == "test" and row["scope"] == "overall"
    }
    if "hgb" in test_metrics and "ewma" in test_metrics:
        ml_mae = test_metrics["hgb"]["mae"]
        ewma_mae = test_metrics["ewma"]["mae"]
        comparison = (
            (ewma_mae - ml_mae) / ewma_mae * 100.0 if ewma_mae > 0 else 0.0
        )
        verdict = "lower" if ml_mae < ewma_mae else "not lower"
        print(
            f"[eval_forecasters] Test verdict: HGB full MAE is {verdict} than "
            f"EWMA ({ml_mae:.6f} vs {ewma_mae:.6f}; {comparison:+.2f}% change)."
        )
    if any(row["split"] == "test" and row["scope"] == "stratum" for row in rows):
        print("[eval_forecasters] Test MAE by stratum (HGB vs EWMA):")
        for stratum in sorted({row["stratum"] for row in rows if row["split"] == "test"}):
            stratum_metrics = {
                row["forecaster"]: row
                for row in rows
                if row["split"] == "test"
                and row["scope"] == "stratum"
                and row["stratum"] == stratum
                and row["forecaster"] in {"ewma", "hgb"}
            }
            if {"ewma", "hgb"} <= stratum_metrics.keys():
                print(
                    f"  {stratum}: HGB={stratum_metrics['hgb']['mae']:.6f}, "
                    f"EWMA={stratum_metrics['ewma']['mae']:.6f}"
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--function-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    evaluate(args.data_dir, args.function_manifest, args.model_dir, args.output)


if __name__ == "__main__":
    main()
