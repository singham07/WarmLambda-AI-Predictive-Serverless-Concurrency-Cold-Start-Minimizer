"""Paired bootstrap inference for simulation policy comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Sequence

import numpy as np


MIN_BOOTSTRAP_RESAMPLES = 10_000
_MAX_BOOTSTRAP_CELLS = 1_000_000


@dataclass(frozen=True)
class BootstrapCI:
    """Mean estimate and percentile confidence interval from paired samples."""

    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    n_pairs: int
    n_clusters: int
    n_resamples: int
    reason: str | None = None


def paired_bootstrap_mean_difference(
    baseline_values: Sequence[float | None],
    policy_values: Sequence[float | None],
    *,
    cluster_ids: Sequence[Hashable] | None = None,
    n_resamples: int = MIN_BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    confidence: float = 0.95,
) -> BootstrapCI:
    """Bootstrap mean ``policy - baseline`` differences using paired units.

    When cluster IDs are supplied, paired differences are averaged within
    each cluster before clusters are sampled with replacement. Use function
    IDs as clusters for real traces and seeds as clusters for synthetic runs.
    """
    if len(baseline_values) != len(policy_values):
        raise ValueError("paired inputs must have equal lengths")
    if cluster_ids is not None and len(cluster_ids) != len(policy_values):
        raise ValueError("cluster_ids must have one entry per paired observation")
    if n_resamples < MIN_BOOTSTRAP_RESAMPLES:
        raise ValueError(
            f"n_resamples must be at least {MIN_BOOTSTRAP_RESAMPLES}"
        )
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    baseline = np.asarray(
        [np.nan if value is None else float(value) for value in baseline_values],
        dtype=np.float64,
    )
    policy = np.asarray(
        [np.nan if value is None else float(value) for value in policy_values],
        dtype=np.float64,
    )
    valid = np.isfinite(baseline) & np.isfinite(policy)
    if cluster_ids is not None:
        valid_clusters = [cluster for cluster, keep in zip(cluster_ids, valid) if keep]
    else:
        valid_clusters = []
    differences = policy[valid] - baseline[valid]
    if not len(differences):
        return BootstrapCI(
            estimate=None,
            ci_low=None,
            ci_high=None,
            n_pairs=0,
            n_clusters=0,
            n_resamples=n_resamples,
            reason="no finite paired observations",
        )

    if cluster_ids is None:
        cluster_means = differences
    else:
        grouped_differences: dict[Hashable, list[float]] = {}
        for cluster, difference in zip(valid_clusters, differences):
            grouped_differences.setdefault(cluster, []).append(float(difference))
        cluster_means = np.asarray(
            [np.mean(values) for values in grouped_differences.values()],
            dtype=np.float64,
        )

    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(n_resamples, dtype=np.float64)
    cluster_count = len(cluster_means)
    draws_per_batch = max(1, min(512, _MAX_BOOTSTRAP_CELLS // cluster_count))
    for batch_start in range(0, n_resamples, draws_per_batch):
        batch_end = min(batch_start + draws_per_batch, n_resamples)
        indices = rng.integers(
            0,
            cluster_count,
            size=(batch_end - batch_start, cluster_count),
        )
        bootstrap_means[batch_start:batch_end] = cluster_means[indices].mean(axis=1)

    tail = (1.0 - confidence) / 2.0
    return BootstrapCI(
        estimate=float(differences.mean()),
        ci_low=float(np.quantile(bootstrap_means, tail)),
        ci_high=float(np.quantile(bootstrap_means, 1.0 - tail)),
        n_pairs=int(len(differences)),
        n_clusters=cluster_count,
        n_resamples=n_resamples,
    )


def bootstrap_mean_ci(
    values: Sequence[float | None],
    *,
    cluster_ids: Sequence[Hashable] | None = None,
    n_resamples: int = MIN_BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    confidence: float = 0.95,
) -> BootstrapCI:
    """Bootstrap a mean and percentile interval, optionally by clusters."""
    return paired_bootstrap_mean_difference(
        np.zeros(len(values), dtype=np.float64),
        values,
        cluster_ids=cluster_ids,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )


def gap_closed(
    no_warming_value: float | None,
    policy_value: float | None,
    oracle_value: float | None,
) -> tuple[float | None, str | None]:
    """Return the fraction of the no-warming-to-oracle gap closed."""
    values = (no_warming_value, policy_value, oracle_value)
    if any(value is None or not np.isfinite(float(value)) for value in values):
        return None, "metric unavailable"
    assert no_warming_value is not None
    assert policy_value is not None
    assert oracle_value is not None
    denominator = float(no_warming_value) - float(oracle_value)
    if denominator == 0.0:
        return None, "zero denominator: no-warming and oracle are equal"
    return (
        (float(no_warming_value) - float(policy_value)) / denominator,
        None,
    )


def cold_starts_avoided_per_extra_instance_second(
    no_warming_cold_starts: float | None,
    policy_cold_starts: float | None,
    no_warming_instance_seconds: float | None,
    policy_instance_seconds: float | None,
) -> tuple[float | None, str | None]:
    """Return avoided cold starts per additional instance-second."""
    values = (
        no_warming_cold_starts,
        policy_cold_starts,
        no_warming_instance_seconds,
        policy_instance_seconds,
    )
    if any(value is None or not np.isfinite(float(value)) for value in values):
        return None, "metric unavailable"
    assert no_warming_cold_starts is not None
    assert policy_cold_starts is not None
    assert no_warming_instance_seconds is not None
    assert policy_instance_seconds is not None
    extra_instance_seconds = (
        float(policy_instance_seconds) - float(no_warming_instance_seconds)
    )
    if extra_instance_seconds <= 0.0:
        return None, "not applicable: no extra instance-seconds"
    return (
        (float(no_warming_cold_starts) - float(policy_cold_starts))
        / extra_instance_seconds,
        None,
    )


def ci_verdict(
    interval: BootstrapCI,
    *,
    higher_is_better: bool = True,
) -> str:
    """Classify a paired difference only when its 95% CI excludes zero."""
    if interval.ci_low is None or interval.ci_high is None:
        return interval.reason or "insufficient data"
    if interval.n_clusters < 2:
        return "no significant difference"
    if interval.ci_low > 0.0:
        return "win" if higher_is_better else "loss"
    if interval.ci_high < 0.0:
        return "loss" if higher_is_better else "win"
    return "no significant difference"
