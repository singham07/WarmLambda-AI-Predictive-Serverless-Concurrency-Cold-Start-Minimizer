"""Utilization-targeting warm-capacity policy."""

from __future__ import annotations

import math

from backend.warmlambda.core.policies.base import Policy, SimState, TrafficHistory


class TargetTracking(Policy):
    """Scale capacity toward a target utilization using current observed load.

    Scale-out is immediate (subject to ``max_step``); scale-in waits through a
    cooldown after scale-out and is then bounded by the same step limit.
    """

    def __init__(
        self,
        target_utilization: float = 0.7,
        scale_out_cooldown_windows: int = 2,
        scale_in_cooldown_windows: int = 2,
        max_step: int = 5,
        max_instances: int = 100,
        concurrency_per_instance: int = 1,
    ) -> None:
        if not 0.0 < target_utilization < 1.0:
            raise ValueError("target_utilization must be between 0 and 1")
        if scale_out_cooldown_windows < 0 or scale_in_cooldown_windows < 0:
            raise ValueError("cooldown windows must be non-negative")
        if max_step < 1:
            raise ValueError("max_step must be at least 1")
        if max_instances < 1 or concurrency_per_instance < 1:
            raise ValueError("instance limits must be at least 1")

        self.target_utilization = target_utilization
        self.scale_out_cooldown_windows = scale_out_cooldown_windows
        self.scale_in_cooldown_windows = scale_in_cooldown_windows
        self.max_step = max_step
        self.max_instances = max_instances
        self.concurrency_per_instance = concurrency_per_instance
        self._scale_in_cooldown = 0
        self.name = "target_tracking"

    def decide(self, history: TrafficHistory, state: SimState) -> int:  # noqa: ARG002
        """Return capacity sized for the current busy-plus-queued load."""
        demand_instances = state.busy_instances + math.ceil(
            state.queue_length / self.concurrency_per_instance
        )
        desired = math.ceil(demand_instances / self.target_utilization)
        desired = min(self.max_instances, desired)
        held = min(self.max_instances, state.held_target)

        if desired > held:
            target = min(desired, held + self.max_step)
            self._scale_in_cooldown = self.scale_out_cooldown_windows
            return target

        if desired < held:
            if self._scale_in_cooldown > 0:
                self._scale_in_cooldown -= 1
                return held
            target = max(desired, held - self.max_step)
            self._scale_in_cooldown = self.scale_in_cooldown_windows
            return target

        if self._scale_in_cooldown > 0:
            self._scale_in_cooldown -= 1
        return held
