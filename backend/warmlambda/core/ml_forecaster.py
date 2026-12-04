"""Compatibility imports for ML forecasters in the top-level models package."""

from models.forecasting.ml_forecaster import (
    GRUForecaster,
    HGBForecaster,
    RidgeForecaster,
)

__all__ = ["GRUForecaster", "HGBForecaster", "RidgeForecaster"]
