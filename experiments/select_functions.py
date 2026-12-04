"""Compatibility entry point for selecting Azure trace workload groups."""

from models.training.select_functions import (
    compute_function_metrics,
    main,
    select_stratified_functions,
)

__all__ = ["compute_function_metrics", "main", "select_stratified_functions"]

if __name__ == "__main__":
    raise SystemExit(main())
