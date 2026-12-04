"""Loader for Microsoft's public Azure Functions Trace 2019 dataset.

The archive contains one invocation CSV and one execution-duration CSV per
day. Invocation counts are expanded into independently uniform arrivals
within each minute, preserving the recorded count and making the result
reproducible for a given seed.
"""

from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path
from typing import Iterator

import numpy as np

from backend.warmlambda.core.traffic import Request


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = ROOT / "data" / "azure"
DATASET_URL = (
    "https://github.com/Azure/AzurePublicDataset/releases/download/"
    "dataset-functions-2019/"
    "azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz"
)
FUNCTION_ID_FIELDS = ("HashOwner", "HashApp", "HashFunction")
MINUTE_COLUMNS = tuple(str(minute) for minute in range(1, 1441))
INVOCATION_COLUMNS = (*FUNCTION_ID_FIELDS, "Trigger", *MINUTE_COLUMNS)
DURATION_COLUMNS = (*FUNCTION_ID_FIELDS, "Average")
_INVOCATION_FILE = re.compile(r"^invocations_per_function_md\.anon\.d(\d{2})\.csv$")
_DURATION_FILE = re.compile(r"^function_durations_percentiles\.anon\.d(\d{2})\.csv$")
DEFAULT_MEAN_EXEC_S = 0.2
DEFAULT_EXEC_SIGMA = 0.5

FunctionId = tuple[str, str, str]


def _missing_dataset_error(data_dir: Path) -> FileNotFoundError:
    return FileNotFoundError(
        "Azure Functions Trace 2019 CSV files were not found. Download "
        f"{DATASET_URL} and extract the archive under {data_dir}; the loader "
        "expects invocations_per_function_md.anon.d01.csv through d14.csv."
    )


def discover_invocation_files(data_dir: Path = DEFAULT_DATA_DIR) -> dict[int, Path]:
    """Find invocation CSVs below *data_dir*, keyed by dataset day (1..14)."""
    files: dict[int, Path] = {}
    if data_dir.exists():
        for path in data_dir.rglob("invocations_per_function_md.anon.d*.csv"):
            match = _INVOCATION_FILE.fullmatch(path.name)
            if match:
                day = int(match.group(1))
                if day in files:
                    raise ValueError(f"Multiple invocation CSVs found for day {day}: {files[day]} and {path}")
                files[day] = path
    if not files:
        raise _missing_dataset_error(data_dir)
    return files


def discover_duration_files(data_dir: Path = DEFAULT_DATA_DIR) -> dict[int, Path]:
    """Find execution-duration CSVs below *data_dir*, keyed by dataset day."""
    files: dict[int, Path] = {}
    if data_dir.exists():
        for path in data_dir.rglob("function_durations_percentiles.anon.d*.csv"):
            match = _DURATION_FILE.fullmatch(path.name)
            if match:
                day = int(match.group(1))
                if day in files:
                    raise ValueError(f"Multiple duration CSVs found for day {day}: {files[day]} and {path}")
                files[day] = path
    return files


def _validate_header(reader: csv.DictReader, required: tuple[str, ...], path: Path) -> None:
    fields = reader.fieldnames or []
    missing = [field for field in required if field not in fields]
    if missing:
        raise ValueError(f"{path} has an invalid CSV schema; missing columns: {missing}")


def _parse_function_id(row: dict[str, str | None], path: Path, row_number: int) -> FunctionId:
    values = tuple((row.get(field) or "").strip() for field in FUNCTION_ID_FIELDS)
    if any(not value for value in values):
        raise ValueError(f"{path}, row {row_number}: function ID contains an empty field")
    return values[0], values[1], values[2]


def iter_invocation_rows(
    path: Path,
    function_ids: set[FunctionId] | None = None,
) -> Iterator[tuple[FunctionId, np.ndarray]]:
    """Yield minute-count vectors for all rows or only requested function IDs.

    With a filter, count values are validated only for selected IDs; row IDs and
    duplicate IDs are still checked across the complete CSV.
    """
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        _validate_header(reader, INVOCATION_COLUMNS, path)
        seen: set[FunctionId] = set()
        for row_number, row in enumerate(reader, start=2):
            function_id = _parse_function_id(row, path, row_number)
            if function_id in seen:
                raise ValueError(f"{path}, row {row_number}: duplicate function ID {function_id!r}")
            seen.add(function_id)
            if function_ids is not None and function_id not in function_ids:
                continue
            raw_counts = [row.get(column) for column in MINUTE_COLUMNS]
            try:
                counts = np.fromiter((int(value) for value in raw_counts if value is not None), dtype=np.int64)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}, row {row_number}: minute counts must be non-negative integers") from error
            if len(counts) != 1440 or np.any(counts < 0):
                raise ValueError(f"{path}, row {row_number}: expected 1,440 non-negative minute counts")
            yield function_id, counts


def _read_function_counts(path: Path, function_id: FunctionId) -> np.ndarray | None:
    matches = [
        counts
        for current_id, counts in iter_invocation_rows(path, {function_id})
        if current_id == function_id
    ]
    return matches[0] if matches else None


def _duration_stats_from_row(
    row: dict[str, str | None],
    path: Path,
    function_id: FunctionId,
) -> tuple[float, float] | None:
    try:
        mean_ms = float(row["Average"] or "")
    except ValueError as error:
        raise ValueError(f"{path} has an invalid Average duration for {function_id!r}") from error
    if not math.isfinite(mean_ms) or mean_ms <= 0:
        return None

    sigma = DEFAULT_EXEC_SIGMA
    try:
        p25 = float(row["percentile_Average_25"] or "")
        p75 = float(row["percentile_Average_75"] or "")
        if math.isfinite(p25) and math.isfinite(p75) and 0 < p25 <= p75:
            sigma = (math.log(p75) - math.log(p25)) / (2 * 0.6744897501960817)
    except (KeyError, ValueError):
        pass
    if not math.isfinite(sigma) or sigma <= 0:
        sigma = DEFAULT_EXEC_SIGMA
    return mean_ms / 1000.0, sigma


def load_duration_stats(
    path: Path,
    function_ids: set[FunctionId],
) -> dict[FunctionId, tuple[float, float]]:
    """Load duration statistics for selected IDs in one pass through a day file."""
    if not path.exists():
        return {}
    if not function_ids:
        return {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        _validate_header(reader, DURATION_COLUMNS, path)
        selected_stats: dict[FunctionId, tuple[float, float]] = {}
        seen: set[FunctionId] = set()
        for row_number, row in enumerate(reader, start=2):
            function_id = _parse_function_id(row, path, row_number)
            if function_id not in function_ids:
                continue
            if function_id in seen:
                raise ValueError(f"{path} contains duplicate duration rows for {function_id!r}")
            seen.add(function_id)
            stats = _duration_stats_from_row(row, path, function_id)
            if stats is not None:
                selected_stats[function_id] = stats
    return selected_stats


def _read_duration(path: Path, function_id: FunctionId) -> tuple[float, float] | None:
    """Return duration mean and lognormal sigma in seconds, if available."""
    return load_duration_stats(path, {function_id}).get(function_id)


def generate_trace(
    function_id: FunctionId,
    day_range: tuple[int, int],
    seed: int,
    data_dir: Path = DEFAULT_DATA_DIR,
    fallback_mean_exec_s: float = DEFAULT_MEAN_EXEC_S,
    fallback_exec_sigma: float = DEFAULT_EXEC_SIGMA,
    minute_range: tuple[int, int] = (0, 1440),
) -> list[Request]:
    """Generate a simulator-compatible trace for one function over inclusive days.

    Args:
        function_id: ``(HashOwner, HashApp, HashFunction)`` from the CSVs.
        day_range: Inclusive dataset-day pair, e.g. ``(1, 3)``.
        seed: Seed for arrival placement and execution-time sampling.
        data_dir: Directory containing the extracted dataset files.
        minute_range: Zero-based, half-open minute slice within each day.
        fallback_mean_exec_s: Lognormal mean if that day's duration row is absent.
        fallback_exec_sigma: Lognormal sigma used without valid duration percentiles.

    Returned timestamps start at zero for the selected minutes of the first
    requested day; selected slices from multiple days are concatenated.
    Duration ``Average`` values in the dataset are milliseconds;
    execution-time percentiles describe 30-second averages, so their IQR is
    only an approximation of individual-invocation spread. A function absent
    from a requested day's invocation file contributes no requests for that day.
    """
    if len(day_range) != 2 or not all(isinstance(day, int) for day in day_range):
        raise ValueError("day_range must be an inclusive (start_day, end_day) pair in 1..14")
    if not 1 <= day_range[0] <= day_range[1] <= 14:
        raise ValueError("day_range must be an inclusive (start_day, end_day) pair in 1..14")
    if (
        len(minute_range) != 2
        or not all(isinstance(minute, int) for minute in minute_range)
        or not 0 <= minute_range[0] < minute_range[1] <= 1440
    ):
        raise ValueError("minute_range must be a non-empty zero-based half-open range within 0..1440")
    for name, value in (
        ("fallback_mean_exec_s", fallback_mean_exec_s),
        ("fallback_exec_sigma", fallback_exec_sigma),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and > 0")

    invocation_files = discover_invocation_files(data_dir)
    duration_files = discover_duration_files(data_dir)
    start_day, end_day = day_range
    missing_days = [day for day in range(start_day, end_day + 1) if day not in invocation_files]
    if missing_days:
        raise FileNotFoundError(
            f"Missing invocation CSVs for day(s) {missing_days} under {data_dir}. "
            "The Azure Functions Trace 2019 archive contains days 01 through 14."
        )

    rng = np.random.default_rng(seed)
    arrival_parts: list[np.ndarray] = []
    duration_parts: list[np.ndarray] = []
    found_function = False

    for day in range(start_day, end_day + 1):
        counts = _read_function_counts(invocation_files[day], function_id)
        if counts is None:
            continue
        found_function = True
        duration_stats = (
            _read_duration(duration_files[day], function_id)
            if day in duration_files else None
        )
        mean_exec_s, sigma = duration_stats or (fallback_mean_exec_s, fallback_exec_sigma)
        day_offset = (day - start_day) * (minute_range[1] - minute_range[0]) * 60

        for minute, count in enumerate(counts[minute_range[0]:minute_range[1]], start=minute_range[0]):
            number = int(count)
            if not number:
                continue
            arrivals = rng.uniform(
                day_offset + (minute - minute_range[0]) * 60,
                day_offset + (minute - minute_range[0] + 1) * 60,
                size=number,
            )
            mu = math.log(mean_exec_s) - 0.5 * sigma**2
            durations = rng.lognormal(mu, sigma, size=number)
            arrival_parts.append(arrivals)
            duration_parts.append(durations)

    if not found_function:
        raise KeyError(
            f"Function {function_id!r} was not found in dataset days {start_day}..{end_day}"
        )
    if not arrival_parts:
        return []
    arrivals = np.concatenate(arrival_parts)
    durations = np.concatenate(duration_parts)
    order = np.argsort(arrivals, kind="stable")
    return [
        Request(id=index, arrival_s=float(arrivals[position]), exec_s=float(durations[position]))
        for index, position in enumerate(order)
    ]


def main() -> int:
    """Allow a concise missing-data diagnostic when run directly."""
    try:
        discover_invocation_files()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2
    print("Azure Functions Trace 2019 invocation CSV files are available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
