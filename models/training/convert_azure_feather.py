"""Convert the combined Azure Functions Trace Feather tables to daily CSVs."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as arrow_csv
import pyarrow.dataset as ds

from backend.warmlambda.core.real_traces import (
    DEFAULT_DATA_DIR,
    DURATION_COLUMNS,
    INVOCATION_COLUMNS,
)


DAY_COLUMN = "day"
DAY_COUNT = 14
DEFAULT_ARCHIVE = Path.home() / "Downloads" / "archive.zip"
SOURCE_MEMBERS = {
    "invocations_per_function_md.feather": (
        "invocations_per_function_md.anon.d{day:02d}.csv",
        INVOCATION_COLUMNS,
    ),
    "function_durations_percentiles.feather": (
        "function_durations_percentiles.anon.d{day:02d}.csv",
        DURATION_COLUMNS,
    ),
}


def _member_for_basename(archive: zipfile.ZipFile, basename: str) -> str:
    matches = [
        item.filename
        for item in archive.infolist()
        if PurePosixPath(item.filename).name == basename
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {basename!r} in the archive; found {len(matches)}."
        )
    return matches[0]


def _validate_source_schema(
    source: Path,
    required_columns: tuple[str, ...],
) -> ds.Dataset:
    dataset = ds.dataset(str(source), format=ds.IpcFileFormat())
    names = set(dataset.schema.names)
    required = {*required_columns, DAY_COLUMN}
    missing = sorted(required - names)
    if missing:
        raise ValueError(f"{source.name} is missing required columns: {missing}")
    return dataset


def _convert_table(
    dataset: ds.Dataset,
    filename_pattern: str,
    columns: tuple[str, ...],
    staged_dir: Path,
    batch_size: int,
) -> set[int]:
    schema = pa.schema([dataset.schema.field(name) for name in columns])
    days_with_rows: set[int] = set()

    with ExitStack() as stack:
        writers = {}
        for day in range(1, DAY_COUNT + 1):
            output_path = staged_dir / filename_pattern.format(day=day)
            output = stack.enter_context(pa.OSFile(str(output_path), "wb"))
            writers[day] = stack.enter_context(
                arrow_csv.CSVWriter(
                    output,
                    schema,
                    write_options=arrow_csv.WriteOptions(include_header=True),
                )
            )

        scan_columns = [*columns, DAY_COLUMN]
        scanner = dataset.scanner(
            columns=scan_columns,
            batch_size=batch_size,
            use_threads=False,
        )
        for batch in scanner.to_batches():
            day_values = batch.column(len(columns))
            for day in range(1, DAY_COUNT + 1):
                mask = pc.equal(day_values, day)
                if pc.any(mask).as_py():
                    days_with_rows.add(day)
                    writers[day].write(batch.filter(mask).select(list(columns)))

    return days_with_rows


def convert_archive(
    archive_path: Path,
    output_dir: Path = DEFAULT_DATA_DIR,
    *,
    batch_size: int = 256,
    overwrite: bool = False,
) -> list[Path]:
    """Stream Feather tables in an archive into the loader's 28 daily CSVs."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Azure dataset archive not found at {archive_path}. "
            "Download the supplied Azure Functions Trace 2019 archive and pass its path."
        )

    final_paths = [
        output_dir / filename_pattern.format(day=day)
        for filename_pattern in (entry[0] for entry in SOURCE_MEMBERS.values())
        for day in range(1, DAY_COUNT + 1)
    ]
    existing = [path for path in final_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite {len(existing)} existing Azure CSV file(s) under "
            f"{output_dir}; pass --overwrite to replace them."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".azure-feather-convert-", dir=output_dir
    ) as temporary_name:
        temporary_dir = Path(temporary_name)
        extracted_dir = temporary_dir / "source"
        staged_dir = temporary_dir / "csv"
        extracted_dir.mkdir()
        staged_dir.mkdir()

        with zipfile.ZipFile(archive_path) as archive:
            for basename in SOURCE_MEMBERS:
                member = _member_for_basename(archive, basename)
                with archive.open(member) as source, (
                    extracted_dir / basename
                ).open("wb") as target:
                    shutil.copyfileobj(source, target, length=8 * 1024 * 1024)

        days_seen: dict[str, set[int]] = {}
        for basename, (filename_pattern, columns) in SOURCE_MEMBERS.items():
            source_path = extracted_dir / basename
            dataset = _validate_source_schema(source_path, columns)
            output_columns = (
                columns
                if basename == "invocations_per_function_md.feather"
                else tuple(name for name in dataset.schema.names if name != DAY_COLUMN)
            )
            days_seen[basename] = _convert_table(
                dataset,
                filename_pattern,
                output_columns,
                staged_dir,
                batch_size,
            )
            missing_days = sorted(set(range(1, DAY_COUNT + 1)) - days_seen[basename])
            if missing_days:
                raise ValueError(
                    f"{basename} has no records for dataset day(s) {missing_days}."
                )

        for path in final_paths:
            staged_path = staged_dir / path.name
            staged_path.replace(path)

    return final_paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace generated CSVs already present in the output directory",
    )
    args = parser.parse_args()
    try:
        paths = convert_archive(
            args.archive,
            args.output_dir,
            batch_size=args.batch_size,
            overwrite=args.overwrite,
        )
    except (FileNotFoundError, FileExistsError, ValueError, zipfile.BadZipFile) as error:
        print(f"[convert_azure_feather] {error}", file=sys.stderr)
        return 2
    print(
        f"[convert_azure_feather] Converted the 14-day Feather tables into "
        f"{len(paths)} CSV files under {args.output_dir}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
