# Models and ML workflows

This directory is the home for model-specific source code, training workflows,
serialized artifacts, cached feature data, and forecast evaluation outputs.

```text
models/
├── forecasting/       # Causal feature construction and runtime ML forecasters
├── training/          # Train, evaluate, and prepare model datasets
├── artifacts/         # API-loadable models and real-trace model artifacts
├── data/cache/        # Generated synthetic feature datasets
└── results/           # Model evaluation tables and metadata outputs
```

The API loads `hgb`, `hgb_q90`, and `gru` from `artifacts/`. Real-trace
forecasters are stored in `artifacts/real_trace/`. The Azure source CSVs remain
in `../data/azure/` because they are input data shared with simulator and
benchmark workflows. Generated model features are cached under `data/cache/`.

Run commands from the repository root. Existing `experiments` command names
remain supported as compatibility entry points:

```bash
python -m experiments.train_forecasters
python -m experiments.eval_forecasters
python -m experiments.select_functions
```

The train/evaluate commands require the local Azure trace files. Model
evaluation outputs are written here under `results/`.
