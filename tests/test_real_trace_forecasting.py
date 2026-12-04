from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.feather as feather

from backend.warmlambda.core.real_traces import (
    FUNCTION_ID_FIELDS,
    MINUTE_COLUMNS,
    discover_invocation_files,
    iter_invocation_rows,
)
from experiments.convert_azure_feather import convert_archive
from experiments.real_trace_forecasting import (
    ABLATIONS,
    DAYS_PER_TRACE,
    MINUTES_PER_DAY,
    TEST_DAYS,
    evaluate_split,
    feature_names,
    feature_rows,
    learn_seasonal_period,
    load_trace_counts,
    materialize_split,
    split_function_ids,
)
from experiments.eval_forecasters import evaluate
from experiments.train_forecasters import train


FUNCTION_IDS = [
    ("owner-a", "app-a", "function-a"),
    ("owner-b", "app-b", "function-b"),
    ("owner-c", "app-c", "function-c"),
]


def _write_day(path: Path, present: tuple[str, str, str] | None = None) -> None:
    columns = [*FUNCTION_ID_FIELDS, "Trigger", *MINUTE_COLUMNS]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        if present is not None:
            row = [*present, "http", *([0] * len(MINUTE_COLUMNS))]
            row[4] = "3"
            writer.writerow(row)


def _write_fixture_days(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for day in range(1, DAYS_PER_TRACE + 1):
        present = FUNCTION_IDS[day - 1] if day <= len(FUNCTION_IDS) else None
        _write_day(
            path / f"invocations_per_function_md.anon.d{day:02d}.csv",
            present,
        )


def test_function_group_split_is_stable_and_disjoint() -> None:
    first = split_function_ids(FUNCTION_IDS, seed=7)
    second = split_function_ids(FUNCTION_IDS, seed=7)

    assert first == second
    assert {name: len(ids) for name, ids in first.items()} == {
        "train": 1,
        "validation": 1,
        "test": 1,
    }
    assert set(first["train"]).isdisjoint(first["validation"])
    assert set(first["train"]).isdisjoint(first["test"])
    assert set(first["validation"]).isdisjoint(first["test"])


def test_load_trace_counts_streams_days_and_hashes_selected_data(tmp_path: Path) -> None:
    _write_fixture_days(tmp_path)
    counts, digest = load_trace_counts(tmp_path, FUNCTION_IDS)
    repeated_counts, repeated_digest = load_trace_counts(tmp_path, FUNCTION_IDS)

    assert digest == repeated_digest
    assert counts[FUNCTION_IDS[0]][0] == 3
    assert counts[FUNCTION_IDS[0]][MINUTES_PER_DAY] == 0
    np.testing.assert_array_equal(counts[FUNCTION_IDS[1]], repeated_counts[FUNCTION_IDS[1]])


def test_filtered_invocation_rows_yields_only_requested_function(tmp_path: Path) -> None:
    path = tmp_path / "invocations.csv"
    _write_day(path, FUNCTION_IDS[0])
    with path.open("a", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow([*FUNCTION_IDS[1], "http", *([0] * 1440)])

    rows = list(iter_invocation_rows(path, {FUNCTION_IDS[0]}))

    assert len(rows) == 1
    assert rows[0][0] == FUNCTION_IDS[0]
    assert rows[0][1][0] == 3


def test_feature_rows_use_only_strictly_prior_minutes() -> None:
    original = np.asarray([2, 4, 8, 100, 200], dtype=np.int64)
    changed_future = np.asarray([2, 4, 8, 999, 888], dtype=np.int64)
    feature, target = feature_rows(original, np.asarray([3]))
    changed_feature, changed_target = feature_rows(changed_future, np.asarray([3]))

    np.testing.assert_array_equal(feature, changed_feature)
    assert target[0] == 100 / 60
    assert changed_target[0] == 999 / 60
    assert feature[0, 59] == 8
    assert len(feature_names()) == ABLATIONS["lags_rolling_calendar"]


def test_seasonal_period_is_selected_from_past_autocorrelation() -> None:
    rng = np.random.default_rng(42)
    repeated_pattern = np.tile(rng.integers(0, 20, size=24), 20)

    assert learn_seasonal_period(repeated_pattern, len(repeated_pattern)) == 24
    assert learn_seasonal_period(np.ones(100), 100) == 1


def test_feature_matrix_is_written_in_chunks_to_memmap(tmp_path: Path) -> None:
    counts = np.zeros(DAYS_PER_TRACE * MINUTES_PER_DAY, dtype=np.int64)
    counts[:3] = [2, 4, 8]
    mapped_x, mapped_y = materialize_split(
        {FUNCTION_IDS[0]: counts},
        [FUNCTION_IDS[0]],
        (1, 1),
        "tiny",
        tmp_path,
        chunk_rows=64,
    )

    assert isinstance(mapped_x, np.memmap)
    assert isinstance(mapped_y, np.memmap)
    assert mapped_x.shape == (MINUTES_PER_DAY, len(feature_names()))
    assert mapped_y[0] == 2 / 60
    assert mapped_x[2, 59] == 4


class _ConstantModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.full(len(features), self.value, dtype=np.float32)


def test_walk_forward_metrics_include_bursts_and_quantile_calibration() -> None:
    series = np.full(DAYS_PER_TRACE * MINUTES_PER_DAY, 60, dtype=np.int64)
    models = {
        "lags_q50": _ConstantModel(1.0),
        "lags_rolling_q50": _ConstantModel(1.0),
        "full_q50": _ConstantModel(1.0),
        "full_q90": _ConstantModel(0.8),
        "full_q95": _ConstantModel(1.0),
    }

    rows = evaluate_split(
        {FUNCTION_IDS[0]: series},
        [FUNCTION_IDS[0]],
        TEST_DAYS,
        "test",
        models,
    )
    hgb = next(row for row in rows if row["forecaster"] == "hgb")

    assert len(rows) == 7
    assert hgb["n_windows"] == 3 * MINUTES_PER_DAY
    assert hgb["mae"] == 0.0
    assert hgb["burst_windows"] == 3 * MINUTES_PER_DAY
    assert hgb["coverage_q90"] == 0.0
    assert hgb["q90_miscalibrated"] is True


def test_training_and_evaluation_round_trip_on_azure_schema_fixture(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "azure"
    _write_fixture_days(data_dir)
    manifest_path = tmp_path / "functions.json"
    manifest_path.write_text(
        json.dumps(
            {
                "selected": {
                    "fixture": [
                        dict(zip(FUNCTION_ID_FIELDS, function_id))
                        for function_id in FUNCTION_IDS
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    model_dir = tmp_path / "models"
    results_dir = tmp_path / "results"

    metadata = train(
        data_dir,
        manifest_path,
        model_dir,
        results_dir,
        seed=7,
        chunk_rows=4_096,
    )
    rows = evaluate(
        data_dir,
        manifest_path,
        model_dir,
        results_dir / "forecast_eval.csv",
    )

    assert metadata["data_hash"]
    assert len(metadata["models"]) == 5
    assert {row["split"] for row in rows} == {"validation", "test"}
    assert {row["scope"] for row in rows} == {"overall", "stratum"}
    assert {row["stratum"] for row in rows if row["scope"] == "stratum"} == {
        "fixture"
    }
    assert {row["forecaster"] for row in rows} >= {"ewma", "hgb"}
    assert (model_dir / "metadata.json").exists()
    assert (results_dir / "forecast_eval.csv").exists()


def test_feather_archive_converter_writes_daily_loader_csvs(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    invocation_data = {
        "HashOwner": ["owner-a"] * 14,
        "HashApp": ["app-a"] * 14,
        "HashFunction": ["function-a"] * 14,
        "Trigger": ["http"] * 14,
        **{
            minute: [
                2 if day == 1 and minute == "1" else 0
                for day in range(1, 15)
            ]
            for minute in MINUTE_COLUMNS
        },
        "day": list(range(1, 15)),
    }
    duration_data = {
        "HashOwner": ["owner-a"] * 14,
        "HashApp": ["app-a"] * 14,
        "HashFunction": ["function-a"] * 14,
        "Average": [200.0] * 14,
        "percentile_Average_25": [100.0] * 14,
        "percentile_Average_75": [300.0] * 14,
        "day": list(range(1, 15)),
    }
    feather.write_feather(
        pa.table(invocation_data),
        source_dir / "invocations_per_function_md.feather",
    )
    feather.write_feather(
        pa.table(duration_data),
        source_dir / "function_durations_percentiles.feather",
    )
    archive_path = tmp_path / "azure.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for path in source_dir.iterdir():
            archive.write(path, f"azure-functions-dataset-2019/{path.name}")

    output_dir = tmp_path / "azure"
    outputs = convert_archive(archive_path, output_dir, batch_size=3)

    assert len(outputs) == 28
    invocation_files = discover_invocation_files(output_dir)
    assert set(invocation_files) == set(range(1, 15))
    function_id, day_one_counts = next(iter_invocation_rows(invocation_files[1]))
    assert function_id == FUNCTION_IDS[0]
    assert day_one_counts[0] == 2
    assert day_one_counts[1:].sum() == 0
    with (output_dir / "function_durations_percentiles.anon.d01.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        duration_header = next(csv.reader(handle))
    assert "Average" in duration_header
    assert "percentile_Average_25" in duration_header
    assert "percentile_Average_75" in duration_header
