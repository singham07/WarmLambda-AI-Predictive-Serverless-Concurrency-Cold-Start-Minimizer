from __future__ import annotations

import numpy as np
import pytest

from backend.warmlambda.core.stats import (
    MIN_BOOTSTRAP_RESAMPLES,
    bootstrap_mean_ci,
    ci_verdict,
    cold_starts_avoided_per_extra_instance_second,
    gap_closed,
    paired_bootstrap_mean_difference,
)


def test_paired_bootstrap_ci_recovers_constant_paired_difference() -> None:
    interval = paired_bootstrap_mean_difference(
        [1.0, 2.0, 3.0],
        [2.0, 3.0, 4.0],
        seed=17,
    )

    assert interval.estimate == 1.0
    assert interval.ci_low == interval.ci_high == 1.0
    assert interval.n_pairs == 3
    assert interval.n_clusters == 3
    assert interval.n_resamples >= MIN_BOOTSTRAP_RESAMPLES


def test_cluster_bootstrap_resamples_function_means() -> None:
    interval = paired_bootstrap_mean_difference(
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 3.0, 2.0, 4.0],
        cluster_ids=["function-a", "function-a", "function-b", "function-b"],
        seed=8,
    )

    assert interval.estimate == 2.5
    assert interval.ci_low == 2.0
    assert interval.ci_high == 3.0
    assert interval.n_clusters == 2


def test_paired_bootstrap_drops_nonfinite_pairs_and_reports_empty_input() -> None:
    interval = paired_bootstrap_mean_difference(
        [1.0, np.nan],
        [3.0, 4.0],
        cluster_ids=["function-a", "function-b"],
    )
    empty = bootstrap_mean_ci([None, float("nan")])

    assert interval.n_pairs == 1
    assert interval.n_clusters == 1
    assert empty.estimate is None
    assert empty.reason == "no finite paired observations"


def test_bootstrap_requires_at_least_ten_thousand_resamples() -> None:
    with pytest.raises(ValueError, match="at least 10000"):
        paired_bootstrap_mean_difference([1.0], [2.0], n_resamples=9_999)


def test_gap_closed_handles_zero_denominator() -> None:
    score, status = gap_closed(4.0, 2.0, 4.0)
    closed, valid_status = gap_closed(10.0, 4.0, 2.0)

    assert score is None
    assert status == "zero denominator: no-warming and oracle are equal"
    assert closed == 0.75
    assert valid_status is None


def test_cold_starts_per_extra_instance_second_handles_no_extra_capacity() -> None:
    efficiency, status = cold_starts_avoided_per_extra_instance_second(
        10.0,
        4.0,
        20.0,
        30.0,
    )
    undefined, undefined_status = cold_starts_avoided_per_extra_instance_second(
        10.0,
        4.0,
        30.0,
        30.0,
    )

    assert efficiency == 0.6
    assert status is None
    assert undefined is None
    assert undefined_status == "not applicable: no extra instance-seconds"


def test_verdict_requires_confidence_interval_to_exclude_zero() -> None:
    from backend.warmlambda.core.stats import BootstrapCI

    positive = BootstrapCI(1.0, 0.2, 1.8, 10, 10, 10_000)
    negative = BootstrapCI(-1.0, -1.8, -0.2, 10, 10, 10_000)
    overlapping = BootstrapCI(0.1, -0.2, 0.4, 10, 10, 10_000)
    one_cluster = BootstrapCI(1.0, 1.0, 1.0, 5, 1, 10_000)

    assert ci_verdict(positive) == "win"
    assert ci_verdict(negative) == "loss"
    assert ci_verdict(overlapping) == "no significant difference"
    assert ci_verdict(one_cluster) == "no significant difference"
    assert ci_verdict(positive, higher_is_better=False) == "loss"
