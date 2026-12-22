"""
Base model interface for forecasting models.
Adapted from NSE-Neuron's BaseModel for use inside OpenAlgo.
"""

from abc import ABC, abstractmethod

import numpy as np


class BaseForecastModel(ABC):
    """Abstract base class for all forecasting models."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train the model on the given data."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using the trained model."""
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> float:
        """Evaluate the model and return a metric (e.g., RMSE)."""
        raise NotImplementedError
