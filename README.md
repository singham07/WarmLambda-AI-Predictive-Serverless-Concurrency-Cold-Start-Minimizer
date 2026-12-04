# WarmLambda AI

WarmLambda AI is a discrete-event simulator and interactive dashboard designed to evaluate and compare warm-capacity policies in serverless computing platforms (inspired by AWS Lambda).

It models the full container lifecycle (cold starts, warm idle states, active execution, eviction, and queue timeouts) and benchmarks predictive keep-alive strategies against reactive and static provisioning baselines. Costs are measured in dimensionless simulation units, providing a controlled environment for algorithmic research without cloud provider costs or deployment overheads.

The standard simulation duration is **3600 seconds (1 hour)** and the default
idle timeout is **60 seconds** for the legacy benchmark. API requests shorter than 600 seconds are
rejected unless they explicitly set `allow_short_runs=true` for diagnostics.

> [!NOTE]
> All simulation results, metrics, and capacity levels are simulated estimates under stated theoretical assumptions. They are not real AWS measurements or billing invoices.

---

## Architecture

The system consists of a modular simulation core, an experiment runner, a FastAPI web service, and a React dashboard:

```mermaid
flowchart LR
    TG[Traffic Generator] --> SIM[Simulator Engine]
    SIM <--> POL["Policy (Forecaster + Capacity + Correction + Budget)"]
    SIM --> MET[Metrics Computer]
    MET --> API[FastAPI Backend]
    API --> DASH[React Dashboard]
```

1. **Traffic Generator**: Produces realistic synthetic arrival traces via Non-Homogeneous Poisson Processes (NHPP) using the Lewis-Shedler thinning algorithm.
2. **Simulator Engine**: A discrete-event execution queue that models container concurrency, instance state transitions, cold-start initialization delays, and request timeout drops.
3. **Policy Subsystem**: Implements online warm-capacity algorithms:
   - **Forecaster**: Predicts next-window arrival rates using causal statistical or trained estimators. ML code and model artifacts are grouped in `models/`.
   - **Capacity**: Sizes capacity to a configurable Poisson demand quantile; Little's Law remains available as a baseline.
   - **Correction**: Reactively boosts capacity based on instantaneous queue length and busy instances.
   - **Budget**: Enforces maximum warm instance ceilings.
4. **Metrics Computer**: Calculates cold-start rates, latency percentiles (p50, p95, p99), total weighted instance costs, resource utilization, and drop rates.
5. **FastAPI Backend**: Serves REST endpoints for scenario inspection, policy runs, comparative batch executions, and aggregated summaries.
6. **React Dashboard**: An interactive, accessible web interface built with React, Vite, and Recharts for exploring trade-offs and visualizing time series.

---

## Installation

### Prerequisites
- Python 3.10+
- Node.js 18+ and npm

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/warmlambda.git
cd warmlambda
```

### 2. Set Up Python Environment
```bash 
# Create and activate virtual environment
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

# Linux / macOS:
source .venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt
```

### 3. Set Up Frontend Environment
```bash
cd frontend
npm install
cd ..
```

---

## Running the Project

### 1. Run the Backend API
Start the FastAPI application with `uvicorn`:

```bash
uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 --reload
```

The API will be accessible at `http://localhost:8000`.
- Interactive Swagger docs: [http://localhost:8000/docs](http://localhost:8000/docs)
- Alternative ReDoc docs: [http://localhost:8000/redoc](http://localhost:8000/redoc)

### 2. Run the Frontend Dashboard
In a separate terminal window:

```bash
cd frontend
npm run dev
```

Open [http://localhost:5173](http://localhost:5173) in your browser. The dashboard connects to the local backend at `http://localhost:8000`.

To run design constraint checks and production builds:
```bash
cd frontend
npm run check
npm run build
```

### Production deployment with Docker

The repository includes a production image that builds the dashboard and serves
it from FastAPI. Build and run it from the repository root:

```bash
docker build -t warmlambda .
docker run --rm -p 8000:8000 warmlambda
```

Open [http://localhost:8000](http://localhost:8000). The API health endpoint is
available at [http://localhost:8000/health](http://localhost:8000/health).

For a separately hosted frontend, set `VITE_API_URL` to the public API URL at
frontend build time and set `ALLOWED_ORIGINS` on the API to a comma-separated
list of allowed frontend origins. When the dashboard is served by this image,
same-origin requests are used automatically.

---

## Running Experiments

Run experiment commands from the repository root.

### Reproduce the full suite

With all 14 Azure Functions Trace 2019 invocation and duration CSV pairs
installed under `data/azure/`, regenerate the documented result tables and
figures in a deterministic order:

```bash
python -m experiments.run_all
```

The runner selects the function manifest, runs the synthetic benchmarks,
trains/evaluates the real-trace forecasters, and generates benchmark-v2
comparisons and Pareto figures. It overwrites outputs owned by these
experiments without deleting unrelated files. Benchmark-v2 runs independent
seeds in up to four worker processes by default; override this with
`--workers N` when running it directly. Completed seeds are checkpointed to
`results/benchmark_v2.partial.csv` until the complete CSV and reports are
written. To reproduce only synthetic outputs when Azure files are unavailable:

```bash
python -m experiments.run_all --synthetic-only
```

Synthetic-only mode explicitly skips Azure selection, training, evaluation,
and real-trace benchmark workloads; any previously generated real-trace files
are left untouched. The full command stops before running if the local
invocation files are missing.

### Individual experiments

1. **Preview traffic** (`results/traffic_preview.png`):
   ```bash
   python -m experiments.preview_traffic
   ```

2. **Convert the supplied Feather archive** (optional; local dataset files
   are ignored by Git):
   ```bash
   python -m experiments.convert_azure_feather "C:\Users\username\Downloads\archive.zip"
   ```

3. **Select the reproducible Azure workload strata**
   (`models/training/selected_functions.json`):
   ```bash
   python -m experiments.select_functions
   ```

4. **Train real-trace forecasters**: writes q50/q90/q95 models, ablations,
   data hash, split IDs, metrics, and versions under `models/artifacts/real_trace/`;
   features are streamed in chunks to temporary disk-backed arrays:
   ```bash
   python -m experiments.train_forecasters
   ```

5. **Evaluate real-trace forecasters** on days 9-11 validation and days 12-14
   test, with function-grouped splits:
   ```bash
   python -m experiments.eval_forecasters
   ```
   Outputs are grouped under `models/results/`.

6. **Run baseline policies** (`results/baselines.csv`):
   ```bash
   python -m experiments.run_baselines
   ```

7. **Diagnose policy separation** (prints interval targets and instance
   creation evidence):
   ```bash
   python -m experiments.diagnose
   ```

8. **Run policy ablations** (prints aggregate cold-start, p95-latency, and
   cost results):
   ```bash
   python -m experiments.run_ablation
   ```

9. **Run the WarmLambda headroom sweep**
   (`results/forecast_policy.csv` and combined `results/final_metrics.csv`):
   ```bash
   python -m experiments.run_forecast_policy
   ```

10. **Run scale-to-zero realistic scenarios** (`results/realistic.csv`,
    `results/realistic_summary.md`, `results/pareto.csv`, and figures under
    `results/figures/`):
    ```bash
    python -m experiments.run_realistic
    ```

11. **Run benchmark v2** (all synthetic scenarios and selected real-trace
    groups; use `--synthetic-only` without Azure files):
    ```bash
    python -m experiments.run_benchmark_v2
    ```
    It writes the sensitivity CSV and outcome figure, `results/summary_v2.md`,
    and cost-versus-cold-start/p99 Pareto figures with paired 95% cluster
    bootstrap intervals. The summary compares every unordered policy pair at
    the reference settings and reports gap-closed metrics, baseline-relative
    cost, and cold starts avoided per extra instance-second. Defaults use five
    seeds, five functions per real-trace stratum, and up to four parallel
    workers. `--bootstrap-resamples` must be at least 10,000. Outcome-figure
    counts are descriptive, while significance-qualified verdicts are in the
    summary. Optional
    `--cost-mode aws-like-assumed` is explicitly assumed and never reports
    provider prices.

For generated policy and forecaster findings, including losses, see
[docs/RESULTS.md](docs/RESULTS.md). The API also exposes
`POST /api/real-trace/run` and `GET /api/benchmark/summary`; the dashboard
Trust panel displays paired confidence intervals, active forecaster, q90
coverage, and per-run assumptions. All outputs are labeled **SIMULATED**.

---

## Running Tests

Run the complete test suite with:

```bash
python -m pytest
```

The verified test count is recorded in [docs/VALIDATION.md](docs/VALIDATION.md).

The test suite validates:
- Hand-computed latency calculations for cold starts and warm instance reuse.
- Request conservation and instance-time non-negativity.
- Monotonic decrease of cold starts under increasing fixed warming.
- Causal isolation and proof of zero future-data leakage in policy decisions.
- Deterministic trace generation across seeds.
- FastAPI endpoint schemas, CORS headers, and error handling.
- Burst-focused SLO, burst cold-start, and readiness metrics.

---

## Folder Structure

```
warmlambda/
├── backend/                   # FastAPI service and simulation runtime
│   ├── api/                   # FastAPI web backend
│   │   ├── main.py            # REST endpoints, CORS, exception handlers
│   │   ├── schemas.py         # Pydantic request and response schemas
│   │   └── services.py        # Simulation runner, downsampling, summary aggregation
│   └── warmlambda/            # Core simulation and forecasting package
│       └── core/              # Simulation, policies, metrics, and forecasters
├── frontend/                  # React dashboard application
│   ├── public/                # Static assets and favicon
│   ├── src/                   # Pages, shared UI, and API helpers
│   └── scripts/               # Frontend checks and developer scripts
├── models/                    # All ML source, workflows, and generated files
│   ├── forecasting/           # ML feature construction and runtime forecasters
│   ├── training/              # Data preparation, training, evaluation, and manifest
│   ├── artifacts/             # Serialized estimators and model metadata
│   ├── data/cache/            # Cached feature datasets
│   └── results/               # Forecaster evaluation tables
├── docs/                      # Technical documentation
│   ├── ASSUMPTIONS.md         # Simulation parameters, defaults, and scenario mappings
│   ├── LIMITATIONS.md         # Differences from real AWS Lambda and explicit non-claims
│   ├── VALIDATION.md          # Test suite proofs, hand-computed cases, and correctness
│   ├── ML_MODEL.md            # Real-trace forecasting evaluation and verdict
│   └── RESULTS.md             # Generated benchmark findings and known failures
├── experiments/               # Simulator benchmarks and compatibility launch commands
│   ├── run_all.py             # Deterministic end-to-end results reproduction
│   ├── preview_traffic.py     # Traffic scenario generation and plotting
│   ├── run_baselines.py       # Baseline policy benchmarking
│   ├── run_forecast_policy.py # WarmLambda policy parameter sweep
│   ├── run_realistic.py       # Scale-to-zero policy comparison
│   └── train_forecasters.py   # Backward-compatible model training command
├── data/                      # Local input datasets, such as data/azure/
├── results/                   # Simulator benchmark outputs and figures
│   ├── figures/               # Presentation and report figures
│   ├── baselines.csv          # Baseline benchmark records
│   ├── benchmark_v2.csv       # Sensitivity runs and policy metrics (generated)
│   ├── forecast_policy.csv    # WarmLambda headroom sweep records
│   └── traffic_preview.png    # 4-panel workload arrival visualization
├── tests/                     # Unit and integration test suite
├── LAUNCH.md                  # Pre-launch verification checklist
├── pytest.ini                 # Pytest configuration
├── requirements.txt           # Python dependency specifications
└── README.md                  # Project overview and instructions
## Testing


```
<<<<<<< HEAD

ML workflow commands remain available through `python -m experiments.train_forecasters`,
`python -m experiments.eval_forecasters`, and `python -m experiments.select_functions`.
Their implementations and generated model files live under `models/`.
=======
Thanks for reviewing my Project !!!!!!
Thank You!
>>>>>>> fd2a0b92c39bb735439929c6cf90d285cafe34ef
