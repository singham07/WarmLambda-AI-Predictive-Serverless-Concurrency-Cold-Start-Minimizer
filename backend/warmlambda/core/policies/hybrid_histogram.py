"""Window-granularity hybrid keep-alive and histogram pre-warming policy."""

from __future__ import annotations

import math
import statistics
from collections import Counter

from backend.warmlambda.core.config import SimConfig
from backend.warmlambda.core.policies.base import Policy, SimState, TrafficHistory


class HybridHistogram(Policy):
    """Use past idle-gap histograms to keep capacity only near predicted demand.

    The implementation approximates invocation times by the midpoint of each
    non-empty completed history window. With too few in-range gaps, it uses a
    fixed keep-alive interval from the latest observed activity.
    """

    def __init__(
        self,
        cfg: SimConfig,
        min_samples: int = 2,
        max_interval_s: float = 4 * 3_600,
        keep_alive_s: float = 60.0,
        headroom: float = 0.5,
    ) -> None:
        if min_samples < 1:
            raise ValueError("min_samples must be at least 1")
        if max_interval_s <= 0 or keep_alive_s < 0 or headroom < 0:
            raise ValueError("time limits and headroom must be non-negative")
        self.cfg = cfg
        self.min_samples = min_samples
        self.max_interval_s = max_interval_s
        self.keep_alive_s = keep_alive_s
        self.headroom = headroom
        self.name = "hybrid_histogram"

    def _target_for_rate(self, rate: float) -> int:
        demand = (
            rate
            * self.cfg.mean_exec_s
            * (1.0 + self.headroom)
            / self.cfg.concurrency_per_instance
        )
        return min(self.cfg.max_instances, max(1, math.ceil(demand)))

    def decide(self, history: TrafficHistory, state: SimState) -> int:  # noqa: ARG002
        """Return a causal keep-alive or pre-warm target from completed windows."""
        if history.window_s <= 0 or not history.counts:
            return 0

        active = [
            (index, count)
            for index, count in enumerate(history.counts)
            if count > 0
        ]
        if not active:
            return 0

        active_indices = [index for index, _ in active]
        gaps = [
            (right - left) * history.window_s
            for left, right in zip(active_indices, active_indices[1:])
            if (right - left) * history.window_s <= self.max_interval_s
        ]
        last_index, last_count = active[-1]
        last_activity_s = (last_index + 0.5) * history.window_s
        elapsed_s = max(0.0, history.now - last_activity_s)
        fallback_rate = last_count / history.window_s

        if len(gaps) < self.min_samples:
            if elapsed_s <= self.keep_alive_s:
                return self._target_for_rate(fallback_rate)
            return 0

        bucket_s = max(history.window_s, 60.0)
        buckets = Counter(int(gap // bucket_s) for gap in gaps)
        mode_bucket = min(
            buckets,
            key=lambda bucket: (-buckets[bucket], bucket),
        )
        mode_gaps = [
            gap for gap in gaps if int(gap // bucket_s) == mode_bucket
        ]
        predicted_gap_s = statistics.median(mode_gaps)
        prewarm_at_s = max(
            0.0,
            predicted_gap_s - self.cfg.init_time_s - history.window_s,
        )
        keep_until_s = predicted_gap_s + self.keep_alive_s

        if prewarm_at_s <= elapsed_s <= keep_until_s:
            mean_active_count = sum(count for _, count in active) / len(active)
            rate = mean_active_count / history.window_s
            return self._target_for_rate(rate)
        return 0
