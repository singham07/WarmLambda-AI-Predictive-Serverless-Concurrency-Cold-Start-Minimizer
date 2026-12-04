"""Statistical report for benchmark-v2 rows."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Hashable

from backend.warmlambda.core.stats import (
    MIN_BOOTSTRAP_RESAMPLES,
    BootstrapCI,
    bootstrap_mean_ci,
    ci_verdict,
    paired_bootstrap_mean_difference,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "results" / "summary_v2.md"
CANDIDATE_POLICIES = ("wl_full", "wl_quantile_full")
BASELINE_POLICIES = (
    "no_warming",
    "fixed_5",
    "reactive",
    "target_tracking",
    "scheduled",
    "hybrid_histogram",
    "oracle",
)
POLICY_ORDER = (*BASELINE_POLICIES, *CANDIDATE_POLICIES)
REFERENCE_CONFIGURATION = {
    "init_time_s": 1.0,
    "idle_timeout_s": 10.0,
    "decision_interval_s": 10.0,
    "epsilon": 0.05,
    "headroom": 0.5,
}


def _number(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value is None or value == "":
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _unit_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("seed", "")), str(row.get("workload_id", ""))


def _cluster_id(row: dict[str, Any]) -> Hashable:
    function_id = row.get("function_id")
    if function_id:
        return str(function_id)
    return f"seed:{row.get('seed', '')}"


def _reference_case_id(rows: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    case_parameters: dict[str, dict[str, Any]] = {}
    for row in rows:
        case_parameters.setdefault(str(row["sweep_case_id"]), row)
    for case_id, row in case_parameters.items():
        if all(
            math.isclose(
                float(row[key]),
                expected,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            for key, expected in REFERENCE_CONFIGURATION.items()
        ):
            return case_id, row
    case_id = next(iter(case_parameters))
    return case_id, case_parameters[case_id]


def _pair_rows(
    scenario_rows: list[dict[str, Any]],
    case_id: str,
    first_policy: str,
    second_policy: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Hashable]]:
    by_policy: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
    for row in scenario_rows:
        if str(row["sweep_case_id"]) == case_id:
            by_policy[str(row["policy"])][_unit_key(row)] = row
    common = sorted(
        set(by_policy[first_policy]) & set(by_policy[second_policy])
    )
    first = [by_policy[first_policy][key] for key in common]
    second = [by_policy[second_policy][key] for key in common]
    clusters = [_cluster_id(row) for row in first]
    return first, second, clusters


def _paired_ci(
    baseline_rows: list[dict[str, Any]],
    policy_rows: list[dict[str, Any]],
    clusters: list[Hashable],
    metric: str,
    *,
    n_resamples: int,
    seed: int,
) -> BootstrapCI:
    return paired_bootstrap_mean_difference(
        [_number(row, metric) for row in baseline_rows],
        [_number(row, metric) for row in policy_rows],
        cluster_ids=clusters,
        n_resamples=n_resamples,
        seed=seed,
    )


def _format_ci(interval: BootstrapCI, digits: int = 4) -> str:
    if interval.estimate is None:
        return interval.reason or "unavailable"
    assert interval.ci_low is not None
    assert interval.ci_high is not None
    return (
        f"{interval.estimate:.{digits}f} "
        f"[{interval.ci_low:.{digits}f}, {interval.ci_high:.{digits}f}]"
    )


def _default_case_summary(
    rows: list[dict[str, Any]],
    case_id: str,
    *,
    n_resamples: int,
    bootstrap_seed: int,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    scenarios = sorted({str(row["scenario"]) for row in rows})
    for scenario_index, scenario in enumerate(scenarios):
        scenario_rows = [row for row in rows if str(row["scenario"]) == scenario]
        policies = {str(row["policy"]) for row in scenario_rows}
        ordered_policies = [policy for policy in POLICY_ORDER if policy in policies]
        for candidate_index, candidate in enumerate(ordered_policies):
            for baseline_index, baseline in enumerate(ordered_policies[:candidate_index]):
                baseline_rows, candidate_rows, clusters = _pair_rows(
                    scenario_rows, case_id, baseline, candidate
                )
                if not baseline_rows:
                    continue
                seed = bootstrap_seed + scenario_index * 100 + baseline_index
                cold_gap_ci = _paired_ci(
                    baseline_rows,
                    candidate_rows,
                    clusters,
                    "cold_start_gap_closed",
                    n_resamples=n_resamples,
                    seed=seed,
                )
                p99_gap_ci = _paired_ci(
                    baseline_rows,
                    candidate_rows,
                    clusters,
                    "p99_latency_gap_closed",
                    n_resamples=n_resamples,
                    seed=seed + 1,
                )
                cold_count_ci = _paired_ci(
                    baseline_rows,
                    candidate_rows,
                    clusters,
                    "cold_start_count",
                    n_resamples=n_resamples,
                    seed=seed + 2,
                )
                p99_ci = _paired_ci(
                    baseline_rows,
                    candidate_rows,
                    clusters,
                    "p99_latency_s",
                    n_resamples=n_resamples,
                    seed=seed + 3,
                )
                efficiency_ci = bootstrap_mean_ci(
                    [
                        _number(row, "cold_starts_avoided_per_extra_instance_second")
                        for row in candidate_rows
                    ],
                    cluster_ids=clusters,
                    n_resamples=n_resamples,
                    seed=seed + 4,
                )
                summaries.append({
                    "scenario": scenario,
                    "candidate": candidate,
                    "baseline": baseline,
                    "n_units": len(baseline_rows),
                    "n_clusters": cold_gap_ci.n_clusters,
                    "cold_gap_ci": cold_gap_ci,
                    "p99_gap_ci": p99_gap_ci,
                    "cold_count_ci": cold_count_ci,
                    "p99_ci": p99_ci,
                    "efficiency_ci": efficiency_ci,
                })
    return summaries


def build_benchmark_summary_payload(
    rows: list[dict[str, Any]],
    *,
    n_resamples: int = MIN_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = 0,
) -> dict[str, Any]:
    """Return JSON-ready paired gap-closed estimates for the benchmark API."""
    if not rows:
        raise ValueError("No benchmark rows available")
    if n_resamples < MIN_BOOTSTRAP_RESAMPLES:
        raise ValueError(
            f"n_resamples must be at least {MIN_BOOTSTRAP_RESAMPLES}"
        )
    case_id, reference_row = _reference_case_id(rows)
    comparisons = _default_case_summary(
        rows,
        case_id,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    if not comparisons:
        raise ValueError("No paired candidate/baseline benchmark rows available")

    def ci_payload(interval: BootstrapCI) -> dict[str, Any]:
        return {
            "estimate": interval.estimate,
            "ci_low": interval.ci_low,
            "ci_high": interval.ci_high,
            "n_pairs": interval.n_pairs,
            "n_clusters": interval.n_clusters,
            "n_resamples": interval.n_resamples,
            "reason": interval.reason,
        }

    return {
        "reference_case": {
            "case_id": case_id,
            **{
                key: reference_row[key]
                for key in REFERENCE_CONFIGURATION
            },
        },
        "n_resamples": n_resamples,
        "comparisons": [
            {
                "scenario": summary["scenario"],
                "candidate": summary["candidate"],
                "baseline": summary["baseline"],
                "n_units": summary["n_units"],
                "n_clusters": summary["n_clusters"],
                "cold_start_gap_closed": ci_payload(summary["cold_gap_ci"]),
                "cold_start_gap_closed_verdict": ci_verdict(
                    summary["cold_gap_ci"]
                ),
                "p99_latency_gap_closed": ci_payload(summary["p99_gap_ci"]),
                "p99_latency_gap_closed_verdict": ci_verdict(
                    summary["p99_gap_ci"]
                ),
                "cold_starts_difference": ci_payload(
                    summary["cold_count_ci"]
                ),
                "p99_latency_difference_s": ci_payload(summary["p99_ci"]),
                "cold_starts_avoided_per_extra_instance_second": ci_payload(
                    summary["efficiency_ci"]
                ),
            }
            for summary in comparisons
        ],
    }


def write_summary_v2(
    rows: list[dict[str, Any]],
    output_path: Path = DEFAULT_SUMMARY,
    *,
    n_resamples: int = MIN_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = 0,
) -> list[dict[str, Any]]:
    """Write paired bootstrap findings to Markdown."""
    if not rows:
        raise ValueError("No benchmark rows available for statistical summary")
    if n_resamples < MIN_BOOTSTRAP_RESAMPLES:
        raise ValueError(
            f"n_resamples must be at least {MIN_BOOTSTRAP_RESAMPLES}"
        )
    case_id, reference_row = _reference_case_id(rows)
    reference_label = (
        f"{case_id}: init={reference_row['init_time_s']}s, "
        f"idle={reference_row['idle_timeout_s']}s, "
        f"decision={reference_row['decision_interval_s']}s, "
        f"epsilon={reference_row['epsilon']}, "
        f"headroom={reference_row['headroom']}"
    )
    summaries = _default_case_summary(
        rows,
        case_id,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    if not summaries:
        raise ValueError("No paired candidate/baseline rows available for summary")

    lines = [
        "# Benchmark-v2 statistical summary",
        "",
        f"- Reference sweep case: `{reference_label}`.",
        f"- Confidence intervals: paired 95% cluster bootstrap, "
        f"{n_resamples:,} resamples, seed {bootstrap_seed}.",
        "- Real-trace resampling clusters are function IDs; synthetic-trace "
        "clusters are seeds. Observations are paired by `(seed, workload_id)`.",
        "- Positive gap-closed differences favor the candidate. A result is "
        "called a win/loss only when its 95% CI excludes zero; otherwise it is "
        "**no significant difference**.",
        "- A gap-closed value is undefined when the no-warming and oracle "
        "reference values are equal (zero denominator); undefined pairs are "
        "excluded from that CI and the valid-pair count is shown.",
        "",
        "## Paired policy comparisons",
        "",
        "Every unordered pair of policies in the reference case appears once. "
        "Gap-closed columns show policy-minus-comparator estimates and 95% "
        "CIs. Raw cold-start and p99 differences are also shown as "
        "policy-minus-comparator; negative values favor the policy. "
        "The efficiency column is cold starts avoided per extra "
        "instance-second versus no-warming.",
        "",
        "| Scenario / real-trace group | Policy | Comparator | n pairs / clusters | "
        "Cold-start gap closed Δ (95% CI) | Verdict | p99 gap closed Δ (95% CI) | "
        "Verdict | Δ cold starts (95% CI) | Δ p99 seconds (95% CI) | "
        "Avoided starts / extra instance-second |",
        "|---|---|---|---:|---|---|---|---|---|---|---:|",
    ]
    for summary in summaries:
        cold_ci = summary["cold_gap_ci"]
        p99_gap_ci = summary["p99_gap_ci"]
        lines.append(
            f"| {summary['scenario']} | {summary['candidate']} | "
            f"{summary['baseline']} | {summary['n_units']} / "
            f"{summary['n_clusters']} | {_format_ci(cold_ci)} "
            f"(n={cold_ci.n_pairs}) | {ci_verdict(cold_ci)} | "
            f"{_format_ci(p99_gap_ci)} (n={p99_gap_ci.n_pairs}) | "
            f"{ci_verdict(p99_gap_ci)} | "
            f"{_format_ci(summary['cold_count_ci'])} | "
            f"{_format_ci(summary['p99_ci'], digits=6)} | "
            f"{_format_ci(summary['efficiency_ci'], digits=6)} |"
        )
    lines.append("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return summaries


def generate_benchmark_v2_reports(
    rows: list[dict[str, Any]],
    *,
    summary_path: Path = DEFAULT_SUMMARY,
    n_resamples: int = MIN_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = 0,
) -> list[dict[str, Any]]:
    """Generate the Markdown statistical summary report."""
    return write_summary_v2(
        rows,
        summary_path,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
    )
