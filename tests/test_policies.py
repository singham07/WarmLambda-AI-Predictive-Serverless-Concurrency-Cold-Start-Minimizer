"""
tests.test_policies
===================
Tests for the baseline policies.
"""

from __future__ import annotations

import math

import pytest

from backend.api.services import instantiate_policy
from backend.warmlambda.core.config import SimConfig
from backend.warmlambda.core.policies.base import Policy, SimState, TrafficHistory
from backend.warmlambda.core.policies.fixed import FixedWarming
from backend.warmlambda.core.policies.hybrid_histogram import HybridHistogram
from backend.warmlambda.core.policies.no_warming import NoWarming
from backend.warmlambda.core.policies.oracle import Oracle
from backend.warmlambda.core.policies.reactive import Reactive
from backend.warmlambda.core.policies.scheduled import Scheduled
from backend.warmlambda.core.policies.target_tracking import TargetTracking
from backend.warmlambda.core.simulator import simulate
from backend.warmlambda.core.traffic import SCENARIOS, Request, generate_trace


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cfg(**overrides) -> SimConfig:
    """Return a SimConfig with sensible test defaults."""
    defaults = dict(
        duration_s=100.0,
        init_time_s=1.0,
        mean_exec_s=0.2,
        exec_sigma=0.5,
        idle_timeout_s=300.0,
        max_instances=100,
        concurrency_per_instance=1,
        queue_timeout_s=10.0,
        decision_interval_s=20.0,
    )
    defaults.update(overrides)
    return SimConfig(**defaults)


def _hist(**overrides) -> TrafficHistory:
    defaults = dict(window_s=20.0, counts=[], now=0.0)
    defaults.update(overrides)
    return TrafficHistory(**defaults)


def _state(**overrides) -> SimState:
    defaults = dict(
        now=0.0,
        ready_instances=0,
        busy_instances=0,
        initializing_instances=0,
        queue_length=0,
        held_target=0,
    )
    defaults.update(overrides)
    return SimState(**defaults)


# ---------------------------------------------------------------------------
# FixedWarming tests
# ---------------------------------------------------------------------------


class TestFixedWarming:
    """FixedWarming always returns the constant n."""

    @pytest.mark.parametrize("n", [0, 1, 5, 10, 20])
    def test_returns_n(self, n: int) -> None:
        policy = FixedWarming(n)
        assert policy.name == f"fixed_{n}"
        h = _hist()
        s = _state()
        assert policy.decide(h, s) == n


# ---------------------------------------------------------------------------
# Reactive tests
# ---------------------------------------------------------------------------


class TestReactive:
    """Reactive scales with busy+queue, respects max_step and cooldown."""

    def test_increases_when_load_grows(self) -> None:
        policy = Reactive(margin=0.0, max_step=100, cooldown_windows=0)
        h = _hist()
        # busy=2, queue=0 -> desired=2
        s = _state(busy_instances=2, queue_length=0, held_target=0)
        assert policy.decide(h, s) == 2

        # busy=5, queue=3 -> desired=8, step limit allows jump from 2 to 8
        s = _state(busy_instances=5, queue_length=3, held_target=2)
        assert policy.decide(h, s) == 8

    def test_respects_max_step(self) -> None:
        policy = Reactive(margin=0.0, max_step=3, cooldown_windows=0)
        h = _hist()
        # held=0, desired=10 -> step limit caps at 3
        s = _state(busy_instances=10, queue_length=0, held_target=0)
        assert policy.decide(h, s) == 3

    def test_respects_cooldown_on_scale_down(self) -> None:
        # margin=0, max_step large, cooldown=2
        policy = Reactive(margin=0.0, max_step=100, cooldown_windows=2)
        h = _hist()

        # Scale up from 0 to 5
        s = _state(busy_instances=5, queue_length=0, held_target=0)
        assert policy.decide(h, s) == 5
        # Cooldown should be active now

        # Next window: load drops to 0, but cooldown prevents scale-down
        s = _state(busy_instances=0, queue_length=0, held_target=5)
        assert policy.decide(h, s) == 5  # cooldown active, cannot scale down

        # Next window: cooldown expired, can scale down
        s = _state(busy_instances=0, queue_length=0, held_target=5)
        assert policy.decide(h, s) == 0


class TestTargetTracking:
    def test_scales_to_target_utilization_and_respects_cooldowns(self) -> None:
        policy = TargetTracking(
            target_utilization=0.7,
            scale_out_cooldown_windows=2,
            scale_in_cooldown_windows=1,
            max_step=5,
        )
        history = _hist()
        assert policy.decide(
            history, _state(busy_instances=7, held_target=0)
        ) == 5
        assert policy.decide(
            history, _state(busy_instances=7, held_target=5)
        ) == 10
        assert policy.decide(history, _state(held_target=10)) == 10
        assert policy.decide(history, _state(held_target=10)) == 10
        assert policy.decide(history, _state(held_target=10)) == 5
        assert policy.decide(history, _state(held_target=5)) == 5
        assert policy.decide(history, _state(held_target=5)) == 0

    def test_caps_capacity_and_accounts_for_instance_concurrency(self) -> None:
        policy = TargetTracking(
            max_instances=10,
            concurrency_per_instance=2,
            max_step=10,
            scale_out_cooldown_windows=0,
        )
        state = _state(busy_instances=4, queue_length=2)
        assert policy.decide(_hist(), state) == 8


class TestScheduled:
    def test_learns_only_from_prior_day_same_hour(self) -> None:
        cfg = _cfg(mean_exec_s=2.0, concurrency_per_instance=1)
        policy = Scheduled(cfg, headroom=0.0)
        window_s = 3_600.0
        history = _hist(window_s=window_s, counts=[10] + [0] * 23, now=86_400.0)
        assert policy.decide(history, _state()) == 1

    def test_returns_zero_without_prior_day_profile(self) -> None:
        policy = Scheduled(_cfg())
        history = _hist(window_s=3_600.0, counts=[10], now=3_600.0)
        assert policy.decide(history, _state()) == 0


class TestHybridHistogram:
    def test_falls_back_to_keep_alive_then_expires(self) -> None:
        policy = HybridHistogram(_cfg(mean_exec_s=1.0), keep_alive_s=30.0)
        history = _hist(window_s=10.0, counts=[2], now=15.0)
        assert policy.decide(history, _state()) == 1
        history.now = 50.0
        assert policy.decide(history, _state()) == 0

    def test_prewarms_only_near_a_past_histogram_gap(self) -> None:
        cfg = _cfg(init_time_s=10.0, mean_exec_s=1.0)
        policy = HybridHistogram(
            cfg,
            min_samples=2,
            max_interval_s=200.0,
            keep_alive_s=10.0,
        )
        # Activity windows 0, 5, 10, and 15 imply three observed 50-second gaps.
        counts = [0] * 20
        for index in (0, 5, 10, 15):
            counts[index] = 2
        history = _hist(window_s=10.0, counts=counts, now=200.0)
        assert policy.decide(history, _state()) == 1

        history.counts = counts[:18]
        history.now = 180.0
        assert policy.decide(history, _state()) == 0

    def test_ignores_unobserved_future_activity(self) -> None:
        policy = HybridHistogram(
            _cfg(init_time_s=1.0),
            min_samples=1,
            keep_alive_s=0.0,
        )
        history = _hist(window_s=10.0, counts=[1], now=100.0)
        assert policy.decide(history, _state()) == 0


# ---------------------------------------------------------------------------
# Cold-start monotonicity test (same trace, increasing fixed n)
# ---------------------------------------------------------------------------


class TestFixedMonotonicity:
    """Cold starts should not increase as fixed n increases on the same trace.

    This test generates ONE trace and runs it through FixedWarming for
    n in [0, 1, 2, 5, 10, 20]. Cold start count should be non-increasing.
    If violated, we explain why in a comment and report it.
    """

    def test_cold_starts_non_increasing(self) -> None:
        cfg = _cfg(duration_s=100.0, decision_interval_s=20.0)
        trace = generate_trace("moderate", cfg, seed=42)

        prev_cold = None
        violations: list[tuple[int, int]] = []  # (n, cold_count)

        counts: dict[int, int] = {}
        for n in [0, 1, 2, 5, 10, 20]:
            policy = FixedWarming(n)
            result = simulate(trace, policy, cfg)
            cold_count = sum(1 for r in result.requests if r.cold and not r.dropped)
            counts[n] = cold_count

            if prev_cold is not None and cold_count > prev_cold:
                violations.append((n, cold_count))
            prev_cold = cold_count

        if violations:
            # Report violations with explanation
            print("\n=== COLD START MONOTONICITY VIOLATIONS ===")
            for n, cold in violations:
                print(f"  FixedWarming({n}): {cold} cold starts")
            print("EXPLANATION:")
            print("  Cold starts can theoretically increase with larger n due to")
            print("  race conditions: proactive instances may steal requests that")
            print("  would have warmed an existing instance, leaving it idle and")
            print("  causing it to expire before the next burst. This is a known")
            print("  artifact of discrete-event simulation with concurrent init.")
            pytest.fail(f"Monotonicity violated for {violations}")

        # If we get here, monotonicity held
        print("  Cold start counts:", counts)


# ---------------------------------------------------------------------------
# Oracle test (sanity check)
# ---------------------------------------------------------------------------


class TestOracle:
    """Oracle cheats by looking at future."""

    def test_name_and_decide(self) -> None:
        cfg = _cfg()
        trace = [Request(id=0, arrival_s=10.0, exec_s=0.5)]
        oracle = Oracle(trace, cfg)
        assert oracle.name == "oracle"
        h = _hist()
        s = _state(now=5.0)  # before the arrival at t=10
        target = oracle.decide(h, s)
        assert target >= 0
        assert target == 1

    def test_decide_after_arrival(self) -> None:
        cfg = _cfg()
        trace = [Request(id=0, arrival_s=10.0, exec_s=0.5)]
        oracle = Oracle(trace, cfg)
        h = _hist()
        s = _state(now=15.0)  # after the arrival
        target = oracle.decide(h, s)
        assert target == 0

    def test_target_is_next_interval_peak_concurrent_capacity(self) -> None:
        cfg = _cfg(
            duration_s=20.0,
            decision_interval_s=5.0,
        )
        trace = [
            Request(0, 0.1, 4.9),
            Request(1, 0.2, 4.8),
            Request(2, 7.0, 1.0),
        ]
        oracle = Oracle(trace, cfg)
        assert oracle.decide(_hist(), _state(now=0.0)) == 2
        assert oracle.decide(_hist(), _state(now=5.0)) == 1

    def test_unaligned_interval_includes_demand_already_active_at_start(self) -> None:
        cfg = _cfg(duration_s=20.0, decision_interval_s=5.0)
        trace = [Request(0, 1.0, 5.0)]
        oracle = Oracle(trace, cfg)
        assert oracle.decide(_hist(), _state(now=3.0)) == 1

    def test_unaligned_interval_excludes_demand_ending_at_start(self) -> None:
        cfg = _cfg(duration_s=20.0, decision_interval_s=5.0)
        trace = [Request(0, 1.0, 2.0)]
        oracle = Oracle(trace, cfg)
        assert oracle.decide(_hist(), _state(now=3.0)) == 0

    @pytest.mark.parametrize("scenario", list(SCENARIOS))
    def test_oracle_has_no_more_cold_starts_than_causal_policies(
        self, scenario: str
    ) -> None:
        cfg = _cfg(
            duration_s=600.0,
            decision_interval_s=20.0,
            init_time_s=1.0,
            idle_timeout_s=10.0,
        )
        trace = generate_trace(scenario, cfg, seed=3)
        oracle_result = simulate(trace, Oracle(trace, cfg), cfg)
        oracle_cold_starts = sum(
            request.cold and not request.dropped for request in oracle_result.requests
        )

        causal_policy_names = (
            "no_warming",
            "fixed",
            "reactive",
            "target_tracking",
            "scheduled",
            "hybrid_histogram",
            "wl_forecast_only",
            "wl_correction_only",
            "wl_full",
            "wl_littles_law",
            "wl_quantile_forecast_only",
            "wl_quantile_full",
        )
        for policy_name in causal_policy_names:
            policy, _ = instantiate_policy(
                policy_name,
                trace,
                cfg,
                fixed_n=5,
                model="ewma",
            )
            result = simulate(trace, policy, cfg)
            cold_starts = sum(
                request.cold and not request.dropped for request in result.requests
            )
            assert oracle_cold_starts <= cold_starts, policy_name

        assert oracle_cold_starts == 0