"""Reproduce the project's canonical experiment outputs from the repository root.

Run ``python -m experiments.run_all`` with the Azure Functions Trace 2019 CSV
files installed locally under ``data/azure``. Use ``--synthetic-only`` to
reproduce synthetic results without running real-trace training/evaluation.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from backend.warmlambda.core.real_traces import (
    DEFAULT_DATA_DIR,
    discover_invocation_files,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "models" / "training" / "selected_functions.json"


def _run_module(
    module: str,
    arguments: list[str] | None = None,
    *,
    env: dict[str, str],
) -> None:
    command = [sys.executable, "-m", module, *(arguments or [])]
    print(f"\n[run_all] Running: {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--real-functions-per-stratum", type=int, default=5)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Skip Azure trace selection, forecasting, and real benchmark workloads.",
    )
    args = parser.parse_args()

    if args.real_functions_per_stratum < 1:
        parser.error("--real-functions-per-stratum must be at least 1")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be a non-empty list without duplicates")

    if not args.synthetic_only:
        try:
            discover_invocation_files(args.data_dir)
        except FileNotFoundError as error:
            print(
                f"{error}\nInstall all 14 Azure invocation CSV files or rerun "
                "with --synthetic-only.",
                file=sys.stderr,
            )
            return 2

    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"

    _run_module("experiments.preview_traffic", env=env)
    if args.synthetic_only:
        print(
            "[run_all] Synthetic-only mode: skipping Azure function selection, "
            "real-trace training/evaluation, and real benchmark workloads. "
            "Existing real-trace outputs are left untouched.",
            flush=True,
        )
    else:
        _run_module(
            "experiments.select_functions",
            ["--data-dir", str(args.data_dir), "--output", str(args.manifest)],
            env=env,
        )

    for module in (
        "experiments.run_baselines",
        "experiments.diagnose",
        "experiments.run_ablation",
        "experiments.run_forecast_policy",
        "experiments.run_realistic",
    ):
        _run_module(module, env=env)

    if not args.synthetic_only:
        _run_module(
            "experiments.train_forecasters",
            [
                "--data-dir",
                str(args.data_dir),
                "--function-manifest",
                str(args.manifest),
            ],
            env=env,
        )
        _run_module(
            "experiments.eval_forecasters",
            [
                "--data-dir",
                str(args.data_dir),
                "--function-manifest",
                str(args.manifest),
            ],
            env=env,
        )

    benchmark_args = [
        "--data-dir",
        str(args.data_dir),
        "--manifest",
        str(args.manifest),
        "--real-functions-per-stratum",
        str(args.real_functions_per_stratum),
        "--seeds",
        *(str(seed) for seed in args.seeds),
    ]
    if args.synthetic_only:
        benchmark_args.append("--synthetic-only")
    _run_module("experiments.run_benchmark_v2", benchmark_args, env=env)

    print(
        "\n[run_all] All requested experiments completed. Results are in results/; "
        "no files outside experiment-owned outputs were deleted.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
