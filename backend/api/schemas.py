"""
api.schemas
===========
Pydantic models and request validation for the WarmLambda AI API.
"""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator
from backend.warmlambda.core.forecaster_registry import (
    FORECASTER_NAMES,
    default_model_name,
)

DISCLAIMER: str = "Simulated estimates under stated assumptions; not real AWS costs."


def _validate_forecaster_name(value: str) -> str:
    if value not in FORECASTER_NAMES:
        raise ValueError(
            f"Unknown forecaster {value!r}; choose {', '.join(FORECASTER_NAMES)}"
        )
    return value


VALID_SCENARIOS = {
    "moderate", "high_load", "extreme", "periodic",
    "scheduled_bursts", "daily_cycle",
}
PolicyType = Literal[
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
    "oracle",
]


class BaseResponse(BaseModel):
    """Base response model including the required simulated disclaimer."""
    disclaimer: str = DISCLAIMER
    simulated: bool = True


class HealthResponse(BaseResponse):
    status: str = "ok"


class ScenarioItem(BaseModel):
    name: str
    description: str


class ScenariosResponse(BaseResponse):
    scenarios: list[ScenarioItem]


class PolicyItem(BaseModel):
    name: str
    description: str
    parameters: dict[str, str]


class PoliciesResponse(BaseResponse):
    policies: list[PolicyItem]


class RunRequest(BaseModel):
    """Request payload for /run."""
    scenario: str = Field(..., description="Traffic scenario name")
    policy: PolicyType = Field(..., description="Warming policy type")
    fixed_n: Optional[int] = Field(default=None, ge=0, description="Instances for fixed policy")
    headroom: float = Field(default=0.5, ge=0.0, le=10.0, description="Safety headroom margin")
    epsilon: float = Field(default=0.05, gt=0.0, lt=1.0, description="Maximum Poisson overflow probability")
    warm_budget: Optional[int] = Field(default=None, ge=0, description="Max warm instance ceiling")
    model: str = Field(default_factory=default_model_name, description="Forecaster name")
    seed: int = Field(default=42, ge=0, description="PRNG seed for trace reproducibility")

    # Optional SimConfig overrides
    init_time_s: Optional[float] = Field(default=None, gt=0.0, description="Cold start initialization time")
    mean_exec_s: Optional[float] = Field(default=None, gt=0.0, description="Mean execution duration")
    duration_s: float = Field(default=3600.0, gt=0.0, le=86400.0, description="Simulation duration (minimum 600 unless allow_short_runs is true)")
    allow_short_runs: bool = Field(default=False, description="Allow diagnostic runs shorter than 600 seconds")
    idle_timeout_s: Optional[float] = Field(default=None, gt=0.0, description="Idle instance timeout")
    max_instances: Optional[int] = Field(default=None, ge=1, le=10000, description="Max concurrent instance limit")
    decision_interval_s: Optional[float] = Field(default=None, gt=0.0, description="Policy decision interval in seconds")

    @model_validator(mode="after")
    def validate_duration(self) -> "RunRequest":
        if self.duration_s < 600.0 and not self.allow_short_runs:
            raise ValueError(
                "duration_s must be at least 600 seconds unless allow_short_runs=true"
            )
        return self

    @field_validator("scenario")
    @classmethod
    def validate_scenario(cls, v: str) -> str:
        if v not in VALID_SCENARIOS:
            raise ValueError(
                f"Unknown scenario '{v}'. Valid scenarios are: {sorted(VALID_SCENARIOS)}"
            )
        return v

    @field_validator("fixed_n")
    @classmethod
    def validate_fixed_n(cls, v: Optional[int], info: Any) -> Optional[int]:
        # If policy is 'fixed', fixed_n should be non-negative integer
        policy = info.data.get("policy")
        if policy == "fixed" and v is None:
            # Default to 5 if not provided
            return 5
        return v

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        return _validate_forecaster_name(value)


class CompareRequest(BaseModel):
    """Request payload for /compare."""
    scenario: str = Field(..., description="Traffic scenario name")
    policies: list[PolicyType] = Field(
        default=["no_warming", "fixed", "reactive", "wl_full"],
        min_length=1,
        description="List of policies to benchmark",
    )
    fixed_n: Optional[int] = Field(default=5, ge=0, description="Instances for fixed policy")
    headroom: float = Field(default=0.5, ge=0.0, le=10.0, description="Safety headroom margin")
    epsilon: float = Field(default=0.05, gt=0.0, lt=1.0, description="Maximum Poisson overflow probability")
    warm_budget: Optional[int] = Field(default=None, ge=0, description="Max warm instance ceiling")
    model: str = Field(default_factory=default_model_name, description="Forecaster name")
    seed: int = Field(default=42, ge=0, description="PRNG seed for trace reproducibility")

    # Optional SimConfig overrides
    init_time_s: Optional[float] = Field(default=None, gt=0.0)
    mean_exec_s: Optional[float] = Field(default=None, gt=0.0)
    duration_s: float = Field(default=3600.0, gt=0.0, le=86400.0)
    allow_short_runs: bool = Field(default=False, description="Allow diagnostic runs shorter than 600 seconds")
    idle_timeout_s: Optional[float] = Field(default=None, gt=0.0)
    max_instances: Optional[int] = Field(default=None, ge=1, le=10000)
    decision_interval_s: Optional[float] = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def validate_duration(self) -> "CompareRequest":
        if self.duration_s < 600.0 and not self.allow_short_runs:
            raise ValueError(
                "duration_s must be at least 600 seconds unless allow_short_runs=true"
            )
        return self

    @field_validator("scenario")
    @classmethod
    def validate_scenario(cls, v: str) -> str:
        if v not in VALID_SCENARIOS:
            raise ValueError(
                f"Unknown scenario '{v}'. Valid scenarios are: {sorted(VALID_SCENARIOS)}"
            )
        return v

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        return _validate_forecaster_name(value)


class RealTraceRunRequest(BaseModel):
    """Run policies against one function from Azure Functions Trace 2019."""

    function_id: tuple[str, str, str] = Field(
        ...,
        description="(HashOwner, HashApp, HashFunction) from the local Azure trace",
    )
    start_day: int = Field(default=1, ge=1, le=14)
    end_day: int = Field(default=1, ge=1, le=14)
    start_minute: int = Field(default=0, ge=0, le=1439)
    end_minute: int = Field(default=1440, ge=1, le=1440)
    policies: list[PolicyType] = Field(
        default=["no_warming", "fixed", "reactive", "wl_full"],
        min_length=1,
    )
    fixed_n: Optional[int] = Field(default=5, ge=0)
    headroom: float = Field(default=0.5, ge=0.0, le=10.0)
    epsilon: float = Field(default=0.05, gt=0.0, lt=1.0)
    warm_budget: Optional[int] = Field(default=None, ge=0)
    model: str = Field(default_factory=default_model_name)
    seed: int = Field(default=42, ge=0)
    init_time_s: Optional[float] = Field(default=None, gt=0.0)
    mean_exec_s: Optional[float] = Field(default=None, gt=0.0)
    idle_timeout_s: Optional[float] = Field(default=None, gt=0.0)
    max_instances: Optional[int] = Field(default=None, ge=1, le=10000)
    decision_interval_s: Optional[float] = Field(default=None, gt=0.0)

    @field_validator("function_id")
    @classmethod
    def validate_function_id(cls, value: tuple[str, str, str]) -> tuple[str, str, str]:
        if any(not item.strip() for item in value):
            raise ValueError("function_id must contain three non-empty hash fields")
        return tuple(item.strip() for item in value)

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        return _validate_forecaster_name(value)

    @model_validator(mode="after")
    def validate_trace_window(self) -> "RealTraceRunRequest":
        if self.end_day < self.start_day:
            raise ValueError("end_day must be greater than or equal to start_day")
        if self.end_minute <= self.start_minute:
            raise ValueError("end_minute must be greater than start_minute")
        selected_minutes = (
            (self.end_day - self.start_day + 1)
            * (self.end_minute - self.start_minute)
        )
        if selected_minutes > 1440:
            raise ValueError("real-trace API runs are limited to 1,440 minutes")
        return self


class IntervalPoint(BaseModel):
    t: float
    arrivals_in_window: int
    forecast_rate: Optional[float]
    predicted_q90_requests: Optional[float] = None
    target: int
    ready: int
    busy: int
    queue_length: int


class CapacityPlanPoint(BaseModel):
    t_start: float
    t_end: float
    observed_requests: int
    predicted_requests: Optional[float]
    predicted_q90_requests: Optional[float] = None
    recommended_warm_instances: int
    ready_instances: int
    cold_starts: int
    avg_latency_s: Optional[float]
    p95_latency_s: Optional[float]
    dropped_requests: int
    estimated_cost_units: float
    shortfall_instances: int


class RunResponse(BaseResponse):
    config: dict[str, Any]
    assumption_set: dict[str, Any]
    metrics: dict[str, Any]
    intervals: list[IntervalPoint]
    capacity_plan: list[CapacityPlanPoint]
    summary: dict[str, Any]
    plan_resolution_s: float


class PolicyRunResult(BaseModel):
    metrics: dict[str, Any]
    active_forecaster: Optional[str] = None
    assumption_set: dict[str, Any]
    intervals: list[IntervalPoint]
    capacity_plan: list[CapacityPlanPoint]
    summary: dict[str, Any]
    plan_resolution_s: float


class CompareResponse(BaseResponse):
    scenario: str
    seed: int
    results: dict[str, PolicyRunResult]
    trace_metadata: dict[str, Any] = Field(default_factory=dict)


class SummaryResponse(BaseResponse):
    summary: dict[str, Any]


class BenchmarkMetricCI(BaseModel):
    estimate: Optional[float]
    ci_low: Optional[float]
    ci_high: Optional[float]
    n_pairs: int
    n_clusters: int
    n_resamples: int
    reason: Optional[str] = None


class BenchmarkComparisonSummary(BaseModel):
    scenario: str
    candidate: str
    baseline: str
    n_units: int
    n_clusters: int
    cold_start_gap_closed: BenchmarkMetricCI
    cold_start_gap_closed_verdict: str
    p99_latency_gap_closed: BenchmarkMetricCI
    p99_latency_gap_closed_verdict: str
    cold_starts_difference: BenchmarkMetricCI
    p99_latency_difference_s: BenchmarkMetricCI
    cost_difference: BenchmarkMetricCI
    candidate_to_baseline_cost_ratio: Optional[float]
    cold_starts_avoided_per_extra_instance_second: BenchmarkMetricCI


class BenchmarkSummaryResponse(BaseResponse):
    reference_case: dict[str, Any]
    comparisons: list[BenchmarkComparisonSummary]
    n_resamples: int
