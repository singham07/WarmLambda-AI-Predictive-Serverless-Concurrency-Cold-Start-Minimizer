"""Causal hourly-profile scheduled warming policy."""

from __future__ import annotations

import math

from backend.warmlambda.core.config import SimConfig
from backend.warmlambda.core.policies.base import Policy, SimState, TrafficHistory


class Scheduled(Policy):
    """Warm capacity from the mean hourly profile observed on prior days only."""

    def __init__(self, cfg: SimConfig, headroom: float = 0.5) -> None:
        if headroom < 0:
            raise ValueError("headroom must be non-negative")
        self.cfg = cfg
        self.headroom = headroom
        self.name = "scheduled"

    def decide(self, history: TrafficHistory, state: SimState) -> int:  # noqa: ARG002
        """Return the prior-days' mean capacity for the current hour."""
        current_day = int(history.now // 86_400)
        current_hour = int((history.now % 86_400) // 3_600)
        matching_counts: list[int] = []

        for index, count in enumerate(history.counts):
            start = index * history.window_s
            end = start + history.window_s
            if int(start // 86_400) >= current_day:
                continue
            if int((end - 1e-9) // 3_600) != int(start // 3_600):
                continue
            hour = int((start % 86_400) // 3_600)
            if hour == current_hour:
                matching_counts.append(count)

        if not matching_counts or history.window_s <= 0:
            return 0

        mean_count = sum(matching_counts) / len(matching_counts)
        expected_concurrency = (
            mean_count
            * self.cfg.mean_exec_s
            / history.window_s
            * (1.0 + self.headroom)
            / self.cfg.concurrency_per_instance
        )
        return min(self.cfg.max_instances, math.ceil(expected_concurrency))
