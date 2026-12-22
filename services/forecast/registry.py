"""
Model registry and cache for OpenAlgo forecasting service.

Provides model caching, signature-based lookup, and warm-start
fine-tuning to minimize deep-learning compute cost.

All models are cached by a signature derived from:
- Symbol + Exchange
- Data hash (last N bars)
- Model type + hyperparameters
- Time step / units
"""
import os
import hashlib
import pickle
from typing import Optional, Tuple, Any, Dict
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .base_model import BaseForecastModel


class ForecastModelRegistry:
    """
    Lightweight model registry that caches trained models to disk.

    Models are stored under a configurable cache directory and keyed
    by a deterministic signature. This enables warm-start fine-tuning
    instead of full retraining on every request.
    """

    def __init__(self, cache_dir: str = None):
        if cache_dir is None:
            # Default cache location inside the forecast service
            base = os.path.dirname(os.path.abspath(__file__))
            cache_dir = os.path.join(base, ".model_cache")
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def _compute_signature(
        self,
        symbol: str,
        exchange: str,
        model_name: str,
        time_step: int,
        units: int,
        df: pd.DataFrame
    ) -> str:
        """
        Compute a deterministic signature for model caching.

        The signature incorporates:
        - Symbol + Exchange (instrument identity)
        - Model hyperparameters
        - Hash of the last 50 close prices (data fingerprint)
        """
        # Create data fingerprint from recent prices
        recent = df['close'].tail(50).astype(str).str.cat(sep='|')
        data_hash = hashlib.md5(recent.encode()).hexdigest()[:12]

        sig = f"{exchange}_{symbol}_{model_name}_ts{time_step}_u{units}_{data_hash}"
        return sig

    def _model_path(self, signature: str) -> str:
        return os.path.join(self.cache_dir, f"{signature}.pkl")

    def get_cached_model(
        self,
        symbol: str,
        exchange: str,
        model_name: str,
        time_step: int,
        units: int,
        df: pd.DataFrame
    ) -> Optional[Tuple[BaseForecastModel, MinMaxScaler, Dict]]:
        """
        Retrieve a cached model if a matching signature exists.

        Returns:
            (model, scaler, metadata) if found, else None
        """
        sig = self._compute_signature(symbol, exchange, model_name, time_step, units, df)
        path = self._model_path(sig)

        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    payload = pickle.load(f)
                return payload['model'], payload['scaler'], payload.get('metadata', {})
            except Exception:
                # Corrupted cache entry - treat as miss
                return None
        return None

    def save_model(
        self,
        symbol: str,
        exchange: str,
        model_name: str,
        time_step: int,
        units: int,
        model: BaseForecastModel,
        scaler: MinMaxScaler,
        metadata: Optional[Dict] = None,
        df: Optional[pd.DataFrame] = None
    ) -> str:
        """
        Persist a trained model + scaler under its signature.
        Returns the signature used.
        """
        if df is None:
            # Cannot compute signature without data fingerprint
            raise ValueError("DataFrame required to compute cache signature")

        sig = self._compute_signature(symbol, exchange, model_name, time_step, units, df)
        path = self._model_path(sig)

        payload = {
            'model': model,
            'scaler': scaler,
            'metadata': metadata or {}
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

        return sig

    def clear_cache(self):
        """Remove all cached models (useful for testing or forced refresh)."""
        import shutil
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)
        os.makedirs(self.cache_dir, exist_ok=True)
