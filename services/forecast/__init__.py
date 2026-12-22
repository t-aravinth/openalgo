"""
Forecast service package for OpenAlgo.

This package provides deep-learning based forecasting (LSTM/BiLSTM/GRU/CNN-LSTM)
that works exclusively with broker-sourced data via OpenAlgo history_service.
No external data sources (nselib, etc.) are used.

All models are cached and support warm-start fine-tuning for minimal compute cost.
Forecasting is a mandatory service (TensorFlow is a hard dependency).
"""

from .runner import (
    run_forecast,
    run_all_models,
    get_best_model,
)
from .registry import ForecastModelRegistry

__all__ = [
    "run_forecast",
    "run_all_models",
    "get_best_model",
    "ForecastModelRegistry",
]
__version__ = "2.0.0"
