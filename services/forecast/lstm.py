"""
LSTM forecasting model adapted from NSE-Neuron for OpenAlgo.

All historical data must be supplied by the caller (OpenAlgo history_service).
No external data fetching is performed inside this module.
"""
import math
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

from .base_model import BaseForecastModel


class LSTMForecastModel(BaseForecastModel):
    """
    Stacked LSTM model for multi-variate stock price forecasting.
    Designed to receive broker-sourced OHLCV data via OpenAlgo.
    """

    def __init__(self, time_step: int = 10, units: int = 64):
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.time_step = time_step
        self.units = units
        self.n_features = None
        self.df_features = None

    def _prepare_data(self, df: pd.DataFrame):
        """Prepare DataFrame using the spread representation."""
        feature_cols = ['close', 'high', 'low']
        df_features = df[feature_cols].copy()
        for col in feature_cols:
            df_features[col] = pd.to_numeric(
                df_features[col].astype(str).str.replace(',', '', regex=False),
                errors='coerce'
            )
        df_features = df_features.dropna()

        # Add prev_close and spread features (same logic as original NSE-Neuron)
        df_features['prev_close'] = df_features['close'].shift(1)
        df_features = df_features.dropna()

        df_model = df_features.copy()
        df_model['high_spread'] = df_features['high'] - df_features['close']
        df_model['low_spread'] = df_features['close'] - df_features['low']
        df_model = df_model[['close', 'high_spread', 'low_spread', 'prev_close']]

        return df_features, df_model

    @staticmethod
    def _create_dataset(dataset, time_step=1):
        dataX, dataY = [], []
        for i in range(len(dataset) - time_step - 1):
            dataX.append(dataset[i:(i + time_step), :])
            dataY.append(dataset[i + time_step, :])
        return np.array(dataX), np.array(dataY)

    def fit(self, X: np.ndarray, y: np.ndarray):
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=0
        )
        self.model.fit(
            X, y,
            epochs=100,
            batch_size=64,
            validation_split=0.1,
            verbose=0,
            callbacks=[early_stop]
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X, verbose=0)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> float:
        preds = self.predict(X)
        return math.sqrt(mean_squared_error(y[:, 0], preds[:, 0]))

    def _build(self):
        model = Sequential()
        model.add(LSTM(self.units, return_sequences=True,
                       input_shape=(self.time_step, self.n_features)))
        model.add(LSTM(self.units, return_sequences=True))
        model.add(LSTM(self.units))
        model.add(Dense(self.n_features))
        model.compile(loss='mean_squared_error', optimizer='adam')
        return model

    def run(self, df: pd.DataFrame):
        """
        Main entry point.
        Expects a DataFrame with at least ['close', 'high', 'low'] columns
        fetched from the connected broker via OpenAlgo history_service.
        """
        df_features, df_model = self._prepare_data(df)
        self.df_features = df_features
        self.n_features = df_model.shape[1]

        df_scaled = self.scaler.fit_transform(df_model)

        # Simple 80/20 split for training (walk-forward validation should be
        # implemented at a higher level for production use)
        train_size = int(len(df_scaled) * 0.8)
        train_data = df_scaled[:train_size]
        test_data = df_scaled[train_size:]

        X_train, y_train = self._create_dataset(train_data, self.time_step)
        X_test, y_test = self._create_dataset(test_data, self.time_step)

        X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], self.n_features)
        X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], self.n_features)

        self.model = self._build()
        self.fit(X_train, y_train)

        rmse = self.evaluate(X_test, y_test)
        return rmse
