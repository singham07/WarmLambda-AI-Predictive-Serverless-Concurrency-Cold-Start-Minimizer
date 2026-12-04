from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from backend.warmlambda.core.real_traces import (
    FUNCTION_ID_FIELDS,
    MINUTE_COLUMNS,
    generate_trace,
)


FUNCTION_ID = ("owner-a", "app-a", "function-a")


def _write_invocation_file(
    path: Path,
    function_id: tuple[str, str, str] = FUNCTION_ID,
    counts: dict[int, int] | None = None,
) -> None:
    row: dict[str, object] = dict(zip(FUNCTION_ID_FIELDS, function_id))
    row["Trigger"] = "http"
    row.update({column: 0 for column in MINUTE_COLUMNS})
    for minute, count in (counts or {}).items():
        row[str(minute)] = count
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*FUNCTION_ID_FIELDS, "Trigger", *MINUTE_COLUMNS])
        writer.writeheader()
        writer.writerow(row)


def _write_duration_file(path: Path, average_ms: float = 100.0) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                *FUNCTION_ID_FIELDS,
                "Average",
                "percentile_Average_25",
                "percentile_Average_75",
            ],
        )
        writer.writeheader()
        writer.writerow({
            **dict(zip(FUNCTION_ID_FIELDS, FUNCTION_ID)),
            "Average": average_ms,
            "percentile_Average_25": 50.0,
            "percentile_Average_75": 200.0,
        })


@pytest.fixture
def azure_fixture(tmp_path: Path) -> Path:
    _write_invocation_file(
        tmp_path / "invocations_per_function_md.anon.d01.csv",
        counts={1: 2},
    )
    _write_invocation_file(
        tmp_path / "invocations_per_function_md.anon.d02.csv",
        counts={2: 1},
    )
    _write_duration_file(tmp_path / "function_durations_percentiles.anon.d01.csv")
    return tmp_path


def test_schema_fixture_expands_counts_inside_recorded_minutes(azure_fixture: Path) -> None:
    first = generate_trace(FUNCTION_ID, (1, 2), seed=12, data_dir=azure_fixture)
    repeat = generate_trace(FUNCTION_ID, (1, 2), seed=12, data_dir=azure_fixture)

    assert first == repeat
    assert [request.id for request in first] == [0, 1, 2]
    assert [request.arrival_s for request in first] == sorted(
        request.arrival_s for request in first
    )
    assert all(0 <= request.arrival_s < 60 for request in first[:2])
    assert 86_460 <= first[2].arrival_s < 86_520
    assert all(request.exec_s > 0 for request in first)


def test_duration_average_and_percentiles_drive_lognormal(azure_fixture: Path) -> None:
    trace = generate_trace(FUNCTION_ID, (1, 1), seed=3, data_dir=azure_fixture)
    rng = np.random.default_rng(3)
    rng.uniform(60, 120, size=2)
    sigma = math.log(4) / (2 * 0.6744897501960817)
    expected = rng.lognormal(math.log(0.1) - 0.5 * sigma**2, sigma, size=2)

    assert sorted(request.exec_s for request in trace) == pytest.approx(
        sorted(expected.tolist())
    )


def test_missing_duration_uses_documented_fallback(azure_fixture: Path) -> None:
    trace = generate_trace(
        FUNCTION_ID,
        (2, 2),
        seed=7,
        data_dir=azure_fixture,
        fallback_mean_exec_s=0.4,
        fallback_exec_sigma=0.2,
    )
    rng = np.random.default_rng(7)
    rng.uniform(86_460, 86_520, size=1)
    expected = rng.lognormal(math.log(0.4) - 0.5 * 0.2**2, 0.2, size=1)

    assert len(trace) == 1
    assert trace[0].exec_s == pytest.approx(expected[0])


def test_absent_function_day_contributes_no_requests(azure_fixture: Path) -> None:
    _write_invocation_file(
        azure_fixture / "invocations_per_function_md.anon.d02.csv",
        function_id=("owner-b", "app-b", "function-b"),
        counts={2: 10},
    )

    trace = generate_trace(FUNCTION_ID, (1, 2), seed=12, data_dir=azure_fixture)

    assert len(trace) == 2
    assert all(request.arrival_s < 60 for request in trace)


def test_minute_range_extracts_a_bounded_slice(azure_fixture: Path) -> None:
    trace = generate_trace(
        FUNCTION_ID,
        (2, 2),
        seed=12,
        data_dir=azure_fixture,
        minute_range=(1, 2),
    )

    assert len(trace) == 1
    assert 0 <= trace[0].arrival_s < 60


def test_missing_data_has_download_instruction(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Download.*extract"):
        generate_trace(FUNCTION_ID, (1, 1), seed=0, data_dir=tmp_path)


def test_rejects_wrong_invocation_schema(tmp_path: Path) -> None:
    path = tmp_path / "invocations_per_function_md.anon.d01.csv"
    path.write_text("HashOwner,HashApp,HashFunction,Trigger,1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid CSV schema"):
        generate_trace(FUNCTION_ID, (1, 1), seed=0, data_dir=tmp_path)
