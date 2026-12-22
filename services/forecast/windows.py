"""Supervised windows and train-only scaling for the forecast models.

The four architectures build the same windows and scale the same way. Both
live here so a change to either cannot land in one model and not the others.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd


class _TrainScaler(Protocol):
    """The part of a scaler these windows use: fit on rows, transform rows."""

    def fit_transform(self, values: np.ndarray) -> np.ndarray: ...

    def transform(self, values: np.ndarray) -> np.ndarray: ...


_PRICE_COLUMNS = ("close", "high", "low")
_MODEL_COLUMNS = ("close", "high_spread", "low_spread", "prev_close")


def prepare_model_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the prepared price rows and model matrix every model trains on.

    Close, high and low are read as numbers, commas stripped. The model
    matrix is the close, the high-close spread, the close-low spread and
    the previous close. A row that cannot be read is dropped, and the first
    row has no previous close so it is dropped too. The four models and the
    cache fingerprint share this, so a column one of them consumes is a
    column the cache sees.

    Args:
        df: Broker bars. It must carry close, high and low.

    Returns:
        Prepared prices with columns ``close``, ``high``, ``low`` and
        ``prev_close``, plus the model matrix with columns ``close``,
        ``high_spread``, ``low_spread`` and ``prev_close``.
    """
    prices = df.loc[:, _PRICE_COLUMNS].copy()
    for column in _PRICE_COLUMNS:
        prices[column] = pd.to_numeric(
            prices[column].astype(str).str.replace(",", "", regex=False),
            errors="coerce",
        )
    prices = prices.dropna()
    prices["prev_close"] = prices["close"].shift(1)
    prices = prices.dropna()
    model = prices.copy()
    model["high_spread"] = prices["high"] - prices["close"]
    model["low_spread"] = prices["close"] - prices["low"]
    return prices, model.loc[:, list(_MODEL_COLUMNS)]


def supervised_windows(dataset: np.ndarray, time_step: int) -> tuple[np.ndarray, np.ndarray]:
    """Build one window per row that still has a target after it.

    A window of ``time_step`` rows predicts the row immediately after it, so
    the newest target is the last row. The loop runs through
    ``len(dataset) - time_step`` starts and keeps every earlier window.

    Args:
        dataset: Rows by features, already scaled.
        time_step: How many rows each window holds.

    Returns:
        Windows of shape ``(samples, time_step, features)`` and targets of
        shape ``(samples, features)``. Both are empty arrays when the series
        is shorter than one window plus its target.
    """
    features = dataset.shape[1] if dataset.ndim == 2 else 0
    samples = len(dataset) - time_step
    if samples <= 0 or features == 0:
        empty_x = np.empty((0, time_step, features))
        empty_y = np.empty((0, features))
        return empty_x, empty_y
    windows = np.array([dataset[i : i + time_step, :] for i in range(samples)])
    targets = np.array([dataset[i + time_step, :] for i in range(samples)])
    return windows, targets


def scale_after_split(
    frame: pd.DataFrame, scaler: _TrainScaler, train_rows: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the scaler on the training rows and transform the holdout with it.

    The holdout starts at ``train_rows``. Its values never enter the fit, so
    a later high or low cannot change how the training rows are scaled.

    Args:
        frame: The feature rows, in time order.
        scaler: The scaler this model keeps, fitted here and reused later.
        train_rows: How many leading rows are training data.

    Returns:
        The scaled training rows and the scaled holdout rows.
    """
    values = frame.to_numpy(dtype=float)
    train = scaler.fit_transform(values[:train_rows])
    holdout = scaler.transform(values[train_rows:])
    return train, holdout
