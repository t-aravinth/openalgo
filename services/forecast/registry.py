"""
Model registry and cache for OpenAlgo forecasting service.

Provides model caching, signature-based lookup, and warm-start
fine-tuning to minimize deep-learning compute cost.

All models are cached by a signature derived from:
- Symbol + Exchange
- Data hash of the feature rows training consumes
- Model type + hyperparameters
- Time step / units
"""

from __future__ import annotations

import hashlib
import os
import pickle
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .base_model import BaseForecastModel
from .windows import prepare_model_data

# What may appear in a cache filename. Anything else is refused before a
# cache path is built.
_NAME_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")


@dataclass(frozen=True)
class CacheKey:
    """The identity a cache entry is stored under, before the data hash.

    The runner and the tools pass these as separate arguments. One object
    keeps the signature, the path check and the write on the same key.
    """

    symbol: str
    exchange: str
    model_name: str
    time_step: int
    units: int


def _name_part(value: str) -> str:
    """Return the value when it is one filename segment, else refuse it.

    A symbol, exchange or model name that contains a separator, a dot or
    anything outside this set can leave the cache directory when it is
    interpolated into the filename. The agent tools and the runner both
    reach this, so the refusal covers a direct call as well as a tool call.

    Args:
        value: One piece of the cache key, as the caller named it.

    Returns:
        The same value, unchanged, when it is a single safe segment.

    Raises:
        ValueError: The value is not a string, or it is not safe as a
            filename segment.
    """
    if not isinstance(value, str) or _NAME_PART.fullmatch(value) is None:
        raise ValueError("Forecast cache name is not a single filename segment.")
    return value


def training_fingerprint(df: pd.DataFrame) -> str:
    """Hash every prepared row training consumes, in order.

    The rows are the ones :func:`prepare_model_data` builds: close, high spread,
    low spread and previous close. A change to any of those, including a
    high or a low that only shows up as a spread, changes the hash. The
    same prepared rows do not.

    Args:
        df: Broker bars, the same frame a model would train on.

    Returns:
        Twelve hex characters. Short on purpose: it is one piece of a
        filename, and a collision only costs a retrain.
    """
    _, model_frame = prepare_model_data(df)
    values = model_frame.to_numpy(dtype="<f8", copy=False)
    digest = hashlib.sha256()
    digest.update("|".join(model_frame.columns).encode("utf-8"))
    digest.update(str(values.shape).encode("ascii"))
    digest.update(values.tobytes())
    return digest.hexdigest()[:12]


class ForecastModelRegistry:
    """Cache trained models by a signature, under one directory.

    The signature is the filename. It is built only from filename-safe
    pieces, and both the load and the save check that the resolved path
    stays inside the cache directory.
    """

    def __init__(self, cache_dir: str | None = None) -> None:
        if cache_dir is None:
            # Default cache location inside the forecast service
            base = Path(__file__).resolve().parent
            cache_dir = str(base / ".model_cache")
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def _compute_signature(self, key: CacheKey, df: pd.DataFrame) -> str:
        """Build the cache key from identity, hyperparameters and the data.

        Symbol and exchange are made filename-safe here. The agent tools and
        the runner forward whatever they were given, so this is the check
        that stops a separator in either from leaving the cache directory.

        Args:
            key: Instrument, exchange, model and the hyperparameters it was
                built with, as the caller named them.
            df: The bars the model would train on.

        Returns:
            A signature safe to use as a single path segment.
        """
        data_hash = training_fingerprint(df)
        return (
            f"{_name_part(key.exchange)}_{_name_part(key.symbol)}_{_name_part(key.model_name)}"
            f"_ts{key.time_step}_u{key.units}_{data_hash}"
        )

    def _model_path(self, signature: str) -> Path:
        """Resolve a signature to a file inside the cache, or refuse it.

        The signature is one segment. A value that resolves elsewhere, or
        that is itself a directory, is not a cache entry.

        Args:
            signature: The key ``_compute_signature`` returned.

        Returns:
            The pickle path, confirmed to sit inside the cache directory.

        Raises:
            ValueError: The path would leave the cache directory.
        """
        root = Path(self.cache_dir).resolve()
        path = (root / f"{signature}.pkl").resolve()
        if path.parent != root or not path.name.endswith(".pkl"):
            raise ValueError("Forecast cache path is outside the cache directory.")
        return path

    def get_cached_model(
        self, key: CacheKey, df: pd.DataFrame
    ) -> tuple[BaseForecastModel, Any, dict[str, Any]] | None:
        """Retrieve a cached model if a matching signature exists.

        Args:
            key: Instrument, exchange, model and the hyperparameters it was
                built with, as the caller named them.
            df: The bars the lookup is for.

        Returns:
            ``(model, scaler, metadata)`` when the entry loads, else None.
            A corrupt entry is a miss.
        """
        path = self._model_path(self._compute_signature(key, df))
        if not path.is_file():
            return None
        try:
            with path.open("rb") as handle:
                payload = pickle.load(handle)
            return payload["model"], payload["scaler"], payload.get("metadata", {})
        except (OSError, pickle.UnpicklingError, KeyError, EOFError, ValueError):
            # A corrupt entry is a miss. The next save replaces it.
            return None

    def save_model(
        self,
        key: CacheKey,
        model: BaseForecastModel,
        scaler: Any,
        df: pd.DataFrame,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Persist a trained model and its scaler under their signature.

        The pickle is written to a temporary file in the cache directory and
        closed before it replaces the destination. A failure deletes the
        temporary file and leaves any existing entry in place.

        Args:
            key: Instrument, exchange, model and the hyperparameters it was
                built with, as the caller named them.
            model: The trained model.
            scaler: The scaler fitted for that model.
            df: The bars the signature is computed from.
            metadata: Stored beside the model. Empty when omitted.

        Returns:
            The signature the entry was stored under.
        """
        sig = self._compute_signature(key, df)
        path = self._model_path(sig)
        payload = {"model": model, "scaler": scaler, "metadata": metadata or {}}
        self._replace(path, payload)
        return sig

    def _replace(self, path: Path, payload: dict[str, Any]) -> None:
        """Write the payload beside the destination, then rename it into place.

        The temporary file is in the cache directory, so the rename does not
        cross filesystems. It is removed if serialization or the rename fails,
        and the destination is only replaced after the write has closed.

        Args:
            path: The destination, already checked to be inside the cache.
            payload: What the pickle holds.
        """
        handle = tempfile.NamedTemporaryFile(
            mode="wb", dir=self.cache_dir, prefix=".forecast-", suffix=".tmp", delete=False
        )
        temporary = Path(handle.name)
        try:
            with handle:
                pickle.dump(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    def clear_cache(self) -> None:
        """Remove all cached models (useful for testing or forced refresh)."""
        import shutil

        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)
        os.makedirs(self.cache_dir, exist_ok=True)
