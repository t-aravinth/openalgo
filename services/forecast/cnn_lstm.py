"""
CNN-LSTM forecasting model adapted from NSE-Neuron for OpenAlgo.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    LSTM,
    Conv1D,
    Dense,
    Flatten,
    MaxPooling1D,
    TimeDistributed,
)
from tensorflow.keras.models import Sequential

from .base_model import BaseForecastModel
from .windows import prepare_model_data, scale_after_split, supervised_windows


class CNNLSTMForecastModel(BaseForecastModel):
    """CNN over short subsequences, then an LSTM, for price forecasting.

    ``time_step`` must equal ``n_seq * sub_steps``; the default is 4 by 5.
    ``fit``, ``predict`` and ``evaluate`` need ``model`` built and
    ``n_features`` set. ``run`` does both, and reshapes each window into
    ``(samples, n_seq, sub_steps, n_features)`` before training.
    """

    def __init__(
        self,
        time_step: int = 20,
        n_seq: int = 4,
        sub_steps: int = 5,
        units: int = 64,
    ) -> None:
        self.model: Sequential | None = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.time_step = time_step
        self.n_seq = n_seq
        self.sub_steps = sub_steps
        self.units = units
        self.n_features: int | None = None

    def _prepare_data(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Prepare prices and the spread matrix used for training."""
        return prepare_model_data(df)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train on scaled windows. ``model`` must already be built.

        Args:
            X: Windows of shape ``(samples, n_seq, sub_steps, n_features)``.
            y: Targets of shape ``(samples, n_features)``, one per window,
                on the same scale as ``X``.
        """
        if self.model is None:
            raise RuntimeError("Build the model before fitting it.")
        early_stop = EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True, verbose=0
        )
        self.model.fit(
            X,
            y,
            epochs=150,
            batch_size=32,
            validation_split=0.1,
            verbose=0,
            callbacks=[early_stop],
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the next scaled row for each window. ``model`` must be fit.

        Args:
            X: Windows of shape ``(samples, n_seq, sub_steps, n_features)``.

        Returns:
            Predictions of shape ``(samples, n_features)``, on the scaler's
            0 to 1 range, not in price units.
        """
        if self.model is None:
            raise RuntimeError("Fit the model before predicting with it.")
        return self.model.predict(X, verbose=0)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> float:
        """Root mean squared error of the close column, on the scaled values.

        Args:
            X: Windows of shape ``(samples, n_seq, sub_steps, n_features)``.
            y: Targets of shape ``(samples, n_features)``. Column 0 is close.

        Returns:
            RMSE between predicted and actual close, both still scaled.
            A smaller value is a closer fit on that scale, not in rupees.
        """
        preds = self.predict(X)
        return math.sqrt(mean_squared_error(y[:, 0], preds[:, 0]))

    def _build(self) -> Sequential:
        model = Sequential()
        model.add(
            TimeDistributed(
                Conv1D(filters=64, kernel_size=3, activation="relu"),
                input_shape=(None, self.sub_steps, self.n_features),
            )
        )
        model.add(TimeDistributed(MaxPooling1D(pool_size=2)))
        model.add(TimeDistributed(Flatten()))
        model.add(LSTM(self.units, activation="relu"))
        model.add(Dense(self.n_features))
        model.compile(loss="mean_squared_error", optimizer="adam")
        return model

    def _as_subsequences(self, windows: np.ndarray) -> np.ndarray:
        """Reshape flat windows into the subsequences this network reads."""
        if self.n_features is None:
            raise RuntimeError("Set the feature count before reshaping windows.")
        return windows.reshape((windows.shape[0], self.n_seq, self.sub_steps, self.n_features))

    def run(self, df: pd.DataFrame) -> float:
        """Fit on the first 80 percent of prepared rows and score the holdout.

        The scaler is fit on the training rows only, then applied to the
        holdout, so holdout prices do not set the scale. Windows include the
        newest target in each split, then each window is reshaped into
        ``n_seq`` subsequences of ``sub_steps``.

        Args:
            df: Broker bars with at least ``close``, ``high`` and ``low``.

        Returns:
            Holdout RMSE of the scaled close, from ``evaluate``.
        """
        _df_features, df_model = self._prepare_data(df)
        self.n_features = df_model.shape[1]
        train_rows = int(len(df_model) * 0.8)
        train_data, test_data = scale_after_split(df_model, self.scaler, train_rows)
        X_train, y_train = supervised_windows(train_data, self.time_step)
        X_test, y_test = supervised_windows(test_data, self.time_step)
        X_train = self._as_subsequences(X_train)
        X_test = self._as_subsequences(X_test)
        self.model = self._build()
        self.fit(X_train, y_train)
        return self.evaluate(X_test, y_test)
