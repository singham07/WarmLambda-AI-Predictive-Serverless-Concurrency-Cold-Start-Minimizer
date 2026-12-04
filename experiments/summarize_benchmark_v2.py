"""Statistical report and cost/quality Pareto plots for benchmark-v2 rows."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Hashable

import numpy as np

from backend.warmlambda.core.stats import (
    MIN_BOOTSTRAP_RESAMPLES,
    BootstrapCI,
    bootstrap_mean_ci,
    ci_verdict,
    paired_bootstrap_mean_difference,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "results" / "summary_v2.md"
DEFAULT_PARETO_COLD_FIGURE = ROOT / "results" / "benchmark_v2_pareto_cold_starts.png"
DEFAULT_PARETO_P99_FIGURE = ROOT / "results" / "benchmark_v2_pareto_p99.png"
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
    "warm_cost_weight": 1.0,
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


def _format_value(value: float | None, digits: int = 4) -> str:
    return "undefined" if value is None else f"{value:.{digits}f}"


def _mean(values: list[float | None]) -> float | None:
    finite = [value for value in values if value is not None and math.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def _cost_ratio(
    candidate_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
) -> float | None:
    candidate_mean = _mean([_number(row, "total_cost") for row in candidate_rows])
    baseline_mean = _mean([_number(row, "total_cost") for row in baseline_rows])
    if candidate_mean is None or baseline_mean is None or baseline_mean == 0.0:
        return None
    return candidate_mean / baseline_mean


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
                cost_ci = _paired_ci(
                    baseline_rows,
                    candidate_rows,
                    clusters,
                    "total_cost",
                    n_resamples=n_resamples,
                    seed=seed + 4,
                )
                efficiency_ci = bootstrap_mean_ci(
                    [
                        _number(row, "cold_starts_avoided_per_extra_instance_second")
                        for row in candidate_rows
                    ],
                    cluster_ids=clusters,
                    n_resamples=n_resamples,
                    seed=seed + 5,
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
                    "cost_ci": cost_ci,
                    "efficiency_ci": efficiency_ci,
                    "cost_ratio": _cost_ratio(candidate_rows, baseline_rows),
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
                "cost_difference": ci_payload(summary["cost_ci"]),
                "candidate_to_baseline_cost_ratio": summary["cost_ratio"],
                "cold_starts_avoided_per_extra_instance_second": ci_payload(
                    summary["efficiency_ci"]
                ),
            }
            for summary in comparisons
        ],
    }


def _pareto_reference_weight(rows: list[dict[str, Any]]) -> float:
    weights = sorted({
        float(row["warm_cost_weight"])
        for row in rows
        if _number(row, "warm_cost_weight") is not None
    })
    if not weights:
        raise ValueError("No finite warm-cost weights available for Pareto plots")
    return (
        REFERENCE_CONFIGURATION["warm_cost_weight"]
        if REFERENCE_CONFIGURATION["warm_cost_weight"] in weights
        else weights[0]
    )


def _pareto_points(
    rows: list[dict[str, Any]],
    y_metric: str,
    *,
    warm_cost_weight: float,
    n_resamples: int,
    bootstrap_seed: int,
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not math.isclose(
            float(row["warm_cost_weight"]),
            warm_cost_weight,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            continue
        grouped[
            (str(row["scenario"]), str(row["sweep_case_id"]), str(row["policy"]))
        ].append(row)

    points_by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for group_index, ((scenario, case_id, policy), group_rows) in enumerate(grouped.items()):
        group_rows.sort(key=_unit_key)
        clusters = [_cluster_id(row) for row in group_rows]
        cost_ci = bootstrap_mean_ci(
            [_number(row, "total_cost") for row in group_rows],
            cluster_ids=clusters,
            n_resamples=n_resamples,
            seed=bootstrap_seed + group_index,
        )
        metric_ci = bootstrap_mean_ci(
            [_number(row, y_metric) for row in group_rows],
            cluster_ids=clusters,
            n_resamples=n_resamples,
            seed=bootstrap_seed + group_index + 1,
        )
        if (
            cost_ci.estimate is None
            or metric_ci.estimate is None
            or cost_ci.ci_low is None
            or cost_ci.ci_high is None
            or metric_ci.ci_low is None
            or metric_ci.ci_high is None
        ):
            continue
        points_by_scenario[scenario].append({
            "case_id": case_id,
            "policy": policy,
            "x": cost_ci.estimate,
            "x_low": cost_ci.ci_low,
            "x_high": cost_ci.ci_high,
            "y": metric_ci.estimate,
            "y_low": metric_ci.ci_low,
            "y_high": metric_ci.ci_high,
        })
    return points_by_scenario


def _pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frontier = [
        point
        for point in points
        if not any(
            other["x"] <= point["x"]
            and other["y"] <= point["y"]
            and (other["x"] < point["x"] or other["y"] < point["y"])
            for other in points
        )
    ]
    return sorted(frontier, key=lambda point: point["x"])


def write_pareto_figure(
    rows: list[dict[str, Any]],
    y_metric: str,
    y_label: str,
    output_path: Path,
    *,
    n_resamples: int = MIN_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = 0,
) -> None:
    """Write scenario-faceted Pareto scatter plots with bootstrap error bars."""
    import matplotlib.pyplot as plt

    warm_cost_weight = _pareto_reference_weight(rows)
    points_by_scenario = _pareto_points(
        rows,
        y_metric,
        warm_cost_weight=warm_cost_weight,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    scenarios = sorted(points_by_scenario)
    if not scenarios:
        raise ValueError(f"No finite rows available for Pareto metric {y_metric!r}")

    columns = min(3, len(scenarios))
    rows_count = math.ceil(len(scenarios) / columns)
    figure, axes = plt.subplots(
        rows_count,
        columns,
        figsize=(6.0 * columns, 4.5 * rows_count),
        squeeze=False,
        constrained_layout=True,
    )
    colors = plt.get_cmap("tab10")
    policies = sorted({
        point["policy"]
        for points in points_by_scenario.values()
        for point in points
    })
    color_by_policy = {
        policy: colors(index % 10) for index, policy in enumerate(policies)
    }
    labeled: set[str] = set()

    for axis_index, scenario in enumerate(scenarios):
        axis = axes.flat[axis_index]
        points = points_by_scenario[scenario]
        for point in points:
            policy = point["policy"]
            axis.errorbar(
                point["x"],
                point["y"],
                xerr=[[
                    max(0.0, point["x"] - point["x_low"])
                ], [
                    max(0.0, point["x_high"] - point["x"])
                ]],
                yerr=[[
                    max(0.0, point["y"] - point["y_low"])
                ], [
                    max(0.0, point["y_high"] - point["y"])
                ]],
                fmt="o" if policy in CANDIDATE_POLICIES else "^",
                markersize=4.5,
                capsize=2,
                alpha=0.7,
                color=color_by_policy[policy],
                label=policy if policy not in labeled else None,
            )
            labeled.add(policy)

        frontier = _pareto_frontier(points)
        if len(frontier) > 1:
            axis.plot(
                [point["x"] for point in frontier],
                [point["y"] for point in frontier],
                color="#555555",
                linestyle=":",
                linewidth=1.0,
                label="observed Pareto frontier" if axis_index == 0 else None,
            )
        axis.set_title(scenario)
        axis.set_xlabel("Mean total cost (reference warm-cost weight = 1)")
        axis.set_ylabel(y_label)
        axis.grid(True, alpha=0.25)

    for axis in axes.flat[len(scenarios):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        figure.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.01),
            ncol=5,
        )
    figure.suptitle(
        f"Benchmark-v2 Pareto frontier with 95% cluster-bootstrap CIs "
        f"({n_resamples:,} resamples; warm-cost weight={warm_cost_weight:g})"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def write_summary_v2(
    rows: list[dict[str, Any]],
    output_path: Path = DEFAULT_SUMMARY,
    *,
    n_resamples: int = MIN_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = 0,
) -> list[dict[str, Any]]:
    """Write paired bootstrap findings and baseline-relative costs to Markdown."""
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
        f"headroom={reference_row['headroom']}, "
        f"warm-cost-weight={reference_row['warm_cost_weight']}"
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
        "- Cost ratios are candidate mean cost divided by the comparator's "
        "mean cost. An undefined ratio means the comparator has zero or "
        "unavailable cost.",
        "",
        "## Paired policy comparisons",
        "",
        "Every unordered pair of policies in the reference case appears once. "
        "Gap-closed columns show policy-minus-comparator estimates and 95% "
        "CIs. Raw cold-start and p99 differences are also shown as "
        "policy-minus-comparator; negative values favor the policy. "
        "The efficiency column is cold starts avoided per extra "
        "instance-second versus no-warming. Cost differences are paired "
        "candidate-minus-baseline instance-cost units.",
        "",
        "| Scenario / real-trace group | Policy | Comparator | n pairs / clusters | "
        "Cold-start gap closed Δ (95% CI) | Verdict | p99 gap closed Δ (95% CI) | "
        "Verdict | Δ cold starts (95% CI) | Δ p99 seconds (95% CI) | "
        "Δ cost (95% CI) | Cost ratio | Avoided starts / extra instance-second |",
        "|---|---|---|---:|---|---|---|---|---|---|---|---:|---:|",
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
            f"{_format_ci(summary['cost_ci'])} | "
            f"{_format_value(summary['cost_ratio'])} | "
            f"{_format_ci(summary['efficiency_ci'], digits=6)} |"
        )
    pareto_weight = _pareto_reference_weight(rows)
    lines.extend([
        "",
        "## Pareto figures",
        "",
        "The figures facet every synthetic scenario and Azure workload stratum. "
        "Each point is a policy/sweep configuration; error bars are 95% "
        "cluster-bootstrap CIs for mean cost and quality. For comparability, "
        f"Pareto plots use warm-cost weight {pareto_weight:g}; other weights "
        "change the cost scale.",
        "",
        "- `benchmark_v2_pareto_cold_starts.png`: total cost versus cold-start rate.",
        "- `benchmark_v2_pareto_p99.png`: total cost versus p99 latency.",
        "",
    ])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return summaries


def generate_benchmark_v2_reports(
    rows: list[dict[str, Any]],
    *,
    summary_path: Path = DEFAULT_SUMMARY,
    cold_starts_path: Path = DEFAULT_PARETO_COLD_FIGURE,
    p99_path: Path = DEFAULT_PARETO_P99_FIGURE,
    n_resamples: int = MIN_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = 0,
) -> list[dict[str, Any]]:
    """Generate the Markdown verdict and both CI-bearing Pareto figures."""
    summaries = write_summary_v2(
        rows,
        summary_path,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    write_pareto_figure(
        rows,
        "cold_start_rate",
        "Cold-start rate",
        cold_starts_path,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    write_pareto_figure(
        rows,
        "p99_latency_s",
        "p99 latency (s)",
        p99_path,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    return summaries
