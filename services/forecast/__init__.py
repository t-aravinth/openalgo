"""
Forecast service package for OpenAlgo.

This package provides deep-learning based forecasting (LSTM/BiLSTM/GRU/CNN-LSTM)
that works exclusively with broker-sourced data via OpenAlgo history_service.
No external data sources (nselib, etc.) are used.

All models are cached and support warm-start fine-tuning for minimal compute cost.
Forecasting is a mandatory service (TensorFlow is a hard dependency).

The runner is not imported here. Importing this package must not load
TensorFlow: the agent resolves a model name before it decides to train, and
that resolution has to work where TensorFlow is not installed. Callers import
``services.forecast.runner`` themselves.
"""

__version__ = "2.0.0"
