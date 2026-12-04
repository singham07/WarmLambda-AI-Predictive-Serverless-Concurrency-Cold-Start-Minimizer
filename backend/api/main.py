"""
api.main
========
FastAPI application for WarmLambda AI.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import csv
import io
import logging
import os
from pathlib import Path
import platform
import sys
import time
import uuid

# Ensure workspace root is in sys.path when the API is launched directly.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.api.logging_config import configure_logging
from backend.api.schemas import (
    DISCLAIMER,
    CompareRequest,
    CompareResponse,
    BenchmarkSummaryResponse,
    HealthResponse,
    PoliciesResponse,
    PolicyItem,
    PolicyRunResult,
    RunRequest,
    RunResponse,
    RealTraceRunRequest,
    ScenarioItem,
    ScenariosResponse,
    SummaryResponse,
)
from backend.api.services import (
    collect_runtime_checks,
    get_benchmark_summary,
    get_results_summary,
    run_comparison,
    run_real_trace_comparison,
    run_single_simulation,
)
from backend.warmlambda.core.forecaster_registry import (
    default_model_name,
    get_forecaster,
)

configure_logging()
logger = logging.getLogger("warmlambda.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Run startup readiness checks and emit deployment diagnostics."""
    checks = collect_runtime_checks()
    default_model = default_model_name()
    default_model_loaded = False
    try:
        get_forecaster(default_model)
        default_model_loaded = True
    except Exception as exc:
        logger.error(
            "Default forecaster %r failed to load at startup: %s",
            default_model,
            exc,
        )

    logger.info(
        "WarmLambda API starting python=%s port=%s static_ui=%s default_model=%s(%s) "
        "results_summary=%s gru_available=%s azure_trace_data=%s allowed_origins=%s",
        platform.python_version(),
        os.getenv("PORT", "8000"),
        checks["static_ui"],
        default_model,
        "loaded" if default_model_loaded else "unavailable",
        checks["results_summary"],
        checks["gru_available"],
        checks["azure_trace_data"],
        ",".join(origins),
    )
    if not checks["static_ui"]:
        logger.warning(
            "Static dashboard not found at %s; serving JSON root message.",
            static_dir / "index.html",
        )
    yield
    logger.info("WarmLambda API shutting down cleanly.")


app = FastAPI(
    title="WarmLambda AI API",
    description="Discrete-event serverless warm-capacity policy simulation and benchmarking API.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for local web frontends and an optional deployed frontend.
origins = [
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
]
configured_origins = os.getenv("ALLOWED_ORIGINS", "")
if configured_origins:
    origins.extend(
        origin.strip()
        for origin in configured_origins.split(",")
        if origin.strip()
    )
origins = list(dict.fromkeys(origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Attach a request ID and log HTTP method, path, status, and duration."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    response.headers["X-Request-ID"] = request_id

    path = request.url.path
    status_code = response.status_code
    if path == "/health" and status_code < 400:
        logger.debug(
            "[%s] %s %s -> %d (%.1f ms)",
            request_id,
            request.method,
            path,
            status_code,
            elapsed_ms,
        )
    elif status_code >= 500:
        logger.error(
            "[%s] %s %s -> %d (%.1f ms)",
            request_id,
            request.method,
            path,
            status_code,
            elapsed_ms,
        )
    elif status_code >= 400:
        logger.warning(
            "[%s] %s %s -> %d (%.1f ms)",
            request_id,
            request.method,
            path,
            status_code,
            elapsed_ms,
        )
    else:
        logger.info(
            "[%s] %s %s -> %d (%.1f ms)",
            request_id,
            request.method,
            path,
            status_code,
            elapsed_ms,
        )
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "-")
    logger.warning(
        "[%s] Validation failed on %s %s: %s",
        request_id,
        request.method,
        request.url.path,
        exc.errors(),
    )
    return JSONResponse(
        status_code=422,
        content={"detail": jsonable_encoder(exc.errors())},
        headers={"X-Request-ID": request_id},
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(
    request: Request, exc: HTTPException
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "-")
    if exc.status_code >= 500:
        logger.error(
            "[%s] HTTP %d on %s %s: %s",
            request_id,
            exc.status_code,
            request.method,
            request.url.path,
            exc.detail,
        )
    else:
        logger.info(
            "[%s] HTTP %d on %s %s: %s",
            request_id,
            exc.status_code,
            request.method,
            request.url.path,
            exc.detail,
        )
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
        headers={"X-Request-ID": request_id},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request, _exc: Exception
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "-")
    logger.exception(
        "[%s] Unhandled exception on %s %s",
        request_id,
        request.method,
        request.url.path,
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "request_id": request_id},
        headers={"X-Request-ID": request_id},
    )


static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", include_in_schema=False)
def serve_dashboard():
    """Serve the interactive WarmLambda simulation dashboard."""
    index_file = static_dir / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "WarmLambda API is running. Visit /docs for OpenAPI specs."}


@app.get("/favicon.svg", include_in_schema=False)
def serve_favicon():
    """Serve the dashboard SVG favicon from the root path when built."""
    favicon_file = static_dir / "favicon.svg"
    if favicon_file.exists():
        return FileResponse(favicon_file, media_type="image/svg+xml")
    raise HTTPException(status_code=404, detail="Not Found")


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return system operational status, readiness checks, and assumptions disclaimer."""
    return HealthResponse(
        status="ok",
        disclaimer=DISCLAIMER,
        checks=collect_runtime_checks(),
    )


@app.get("/scenarios", response_model=ScenariosResponse, tags=["Scenarios"])
def get_scenarios() -> ScenariosResponse:
    """List available traffic scenarios with one-line descriptions."""
    scenarios = [
        ScenarioItem(
            name="moderate",
            description="Base 3 req/s ± 30 % sine wave with a 1200 s period.",
        ),
        ScenarioItem(
            name="high_load",
            description="Base 30 req/s with a linear ramp from 0.6× to 1.4× over the duration.",
        ),
        ScenarioItem(
            name="extreme",
            description="Base 2 req/s with 3-6 random unpredictable spikes of 15× lasting 30-120 s each.",
        ),
        ScenarioItem(
            name="periodic",
            description="Base 5 req/s with 60 % sine wave amplitude and a 600 s period.",
        ),
        ScenarioItem(
            name="scheduled_bursts",
            description="Base 1 req/s with 12 req/s bursts lasting 60 s every 600 s, starting at 300 s with up to 5 s jitter.",
        ),
        ScenarioItem(
            name="daily_cycle",
            description="Compressed day with period 1800 s, trough 0.5 req/s, morning ramp over 120 s to a 20 req/s plateau lasting 600 s, then decay.",
        ),
    ]
    return ScenariosResponse(scenarios=scenarios, disclaimer=DISCLAIMER)


@app.get("/policies", response_model=PoliciesResponse, tags=["Policies"])
def get_policies() -> PoliciesResponse:
    """List available warm-capacity policies and their parameter descriptions."""
    policies = [
        PolicyItem(
            name="no_warming",
            description="On-demand baseline maintaining 0 warm instances; every idle expiry causes a cold start.",
            parameters={},
        ),
        PolicyItem(
            name="fixed",
            description="Holds a constant number of warm instances regardless of traffic fluctuations.",
            parameters={"fixed_n": "Number of warm instances to hold (int >= 0, default 5)"},
        ),
        PolicyItem(
            name="reactive",
            description="Scales warm capacity in response to observed current load with bounded step sizes and cooldown.",
            parameters={},
        ),
        PolicyItem(
            name="target_tracking",
            description="Causally scales capacity toward 70% utilization with bounded steps and cooldowns.",
            parameters={},
        ),
        PolicyItem(
            name="scheduled",
            description="Uses the mean hourly arrival profile from prior simulated days only.",
            parameters={"headroom": "Safety margin above historical mean concurrency (default 0.5)"},
        ),
        PolicyItem(
            name="hybrid_histogram",
            description="Uses completed-window idle-gap histograms for pre-warming, with keep-alive fallback while learning.",
            parameters={
                "headroom": "Safety margin above estimated concurrency (default 0.5)",
            },
        ),
        PolicyItem(
            name="wl_forecast_only",
            description="WarmLambda proactive sizing using a forecast and Little's Law.",
            parameters={
                "headroom": "Proactive safety margin multiplier above Little's Law (float >= 0.0, default 0.5)",
                "model": "hgb, hgb_q90, ewma, ewma_trend, seasonal, persistence, or gru.",
            },
        ),
        PolicyItem(
            name="wl_correction_only",
            description="WarmLambda reactive concurrency adjustment tracking instantaneous active + queued load.",
            parameters={
                "headroom": "Headroom margin multiplier on current concurrency (float >= 0.0, default 0.5)",
                "model": "hgb, hgb_q90, ewma, ewma_trend, seasonal, persistence, or gru.",
            },
        ),
        PolicyItem(
            name="wl_full",
            description="Complete WarmLambda hybrid policy combining proactive EWMA forecast with reactive concurrency correction.",
            parameters={
                "headroom": "Safety margin multiplier on both forecast and load (float >= 0.0, default 0.5)",
                "model": "hgb, hgb_q90, ewma, ewma_trend, seasonal, persistence, or gru.",
            },
        ),
        PolicyItem(
            name="wl_littles_law",
            description="Forecast-only baseline using Little's Law and the configured headroom.",
            parameters={
                "headroom": "Safety margin above mean concurrency (float >= 0.0, default 0.5)",
                "model": "hgb, hgb_q90, ewma, ewma_trend, seasonal, persistence, or gru.",
            },
        ),
        PolicyItem(
            name="wl_quantile_forecast_only",
            description="Forecast-only capacity from a Poisson concurrent-demand quantile.",
            parameters={
                "epsilon": "Maximum allowed Poisson overflow probability (float between 0 and 1, default 0.05)",
                "model": "hgb, hgb_q90, ewma, ewma_trend, seasonal, persistence, or gru.",
            },
        ),
        PolicyItem(
            name="wl_quantile_full",
            description="Poisson-quantile forecast capacity with reactive busy-plus-queue correction.",
            parameters={
                "epsilon": "Maximum allowed Poisson overflow probability (float between 0 and 1, default 0.05)",
                "headroom": "Reactive correction margin (float >= 0.0, default 0.5)",
                "model": "hgb, hgb_q90, ewma, ewma_trend, seasonal, persistence, or gru.",
            },
        ),
        PolicyItem(
            name="oracle",
            description="Unreachable upper bound that uses future arrival and execution times, with idealized instant provisioning, for the next interval's peak demand.",
            parameters={},
        ),
    ]
    return PoliciesResponse(policies=policies, disclaimer=DISCLAIMER)


@app.post("/run", response_model=RunResponse, tags=["Simulation"])
def run_simulation(req: RunRequest) -> RunResponse:
    """Run one simulation scenario and return config, metrics, and downsampled intervals."""
    sim_data = run_single_simulation(req)
    return RunResponse(
        config=sim_data["config"],
        assumption_set=sim_data["assumption_set"],
        metrics=sim_data["metrics"],
        intervals=sim_data["intervals"],
        capacity_plan=sim_data["capacity_plan"],
        summary=sim_data["summary"],
        plan_resolution_s=sim_data["plan_resolution_s"],
        disclaimer=DISCLAIMER,
    )


@app.post("/compare", response_model=CompareResponse, tags=["Simulation"])
def compare_policies(req: CompareRequest) -> CompareResponse:
    """Benchmark multiple policies side-by-side on the exact same generated trace."""
    comp_data = run_comparison(req)
    results_map: dict[str, PolicyRunResult] = {
        pol_name: PolicyRunResult(
            metrics=data["metrics"],
            active_forecaster=data["active_forecaster"],
            assumption_set=data["assumption_set"],
            intervals=data["intervals"],
            capacity_plan=data["capacity_plan"],
            summary=data["summary"],
            plan_resolution_s=data["plan_resolution_s"],
        )
        for pol_name, data in comp_data["results"].items()
    }
    return CompareResponse(
        scenario=comp_data["scenario"],
        seed=comp_data["seed"],
        results=results_map,
        trace_metadata=comp_data.get("trace_metadata", {}),
        disclaimer=DISCLAIMER,
    )


@app.post(
    "/api/real-trace/run",
    response_model=CompareResponse,
    tags=["Simulation"],
)
def run_real_trace(req: RealTraceRunRequest) -> CompareResponse:
    """Run selected policies against a local Azure Functions Trace function."""
    data = run_real_trace_comparison(req)
    results = {
        policy_name: PolicyRunResult(**policy_result)
        for policy_name, policy_result in data["results"].items()
    }
    return CompareResponse(
        scenario=data["scenario"],
        seed=data["seed"],
        results=results,
        trace_metadata=data["trace_metadata"],
        disclaimer=DISCLAIMER,
    )


@app.post("/plan/export", tags=["Simulation"])
def export_capacity_plan(req: RunRequest) -> StreamingResponse:
    """Export one policy's complete capacity plan as an Excel-compatible CSV."""
    sim_data = run_single_simulation(req)
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow([
        "time_start_s", "time_end_s", "observed_requests", "predicted_requests",
        "recommended_warm_instances", "ready_instances", "cold_starts",
        "avg_latency_s", "p95_latency_s", "dropped_requests",
        "shortfall_instances",
    ])
    for point in sim_data["capacity_plan"]:
        writer.writerow([
            point.t_start, point.t_end, point.observed_requests,
            point.predicted_requests, point.recommended_warm_instances,
            point.ready_instances, point.cold_starts, point.avg_latency_s,
            point.p95_latency_s, point.dropped_requests,
            point.shortfall_instances,
        ])
    headers = {"Content-Disposition": 'attachment; filename="capacity_plan.csv"'}
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers=headers,
    )


@app.get("/results/summary", response_model=SummaryResponse, tags=["Results"])
def get_summary() -> SummaryResponse:
    """Return aggregated benchmark metrics (mean, std) from results/final_metrics.csv."""
    summary_data = get_results_summary()
    return SummaryResponse(summary=summary_data, disclaimer=DISCLAIMER)


@app.get(
    "/api/benchmark/summary",
    response_model=BenchmarkSummaryResponse,
    tags=["Results"],
)
def get_benchmark_v2_summary() -> BenchmarkSummaryResponse:
    """Return paired gap-closed estimates and bootstrap CIs for benchmark v2."""
    summary_data = get_benchmark_summary()
    return BenchmarkSummaryResponse(**summary_data, disclaimer=DISCLAIMER)


@app.get("/{frontend_path:path}", include_in_schema=False)
def serve_frontend_route(frontend_path: str):
    """Serve the single-page frontend for browser history routes."""
    frontend_routes = {"experiment-results", "method", "privacy", "terms"}
    clean_path = frontend_path.strip("/")
    if clean_path in frontend_routes and (static_dir / "index.html").exists():
        return FileResponse(static_dir / "index.html")
    raise HTTPException(status_code=404, detail="Not Found")
