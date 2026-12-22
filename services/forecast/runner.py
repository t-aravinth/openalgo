"""
Main forecast runner for OpenAlgo.

This module provides the high-level interface that should be called
from OpenAlgo research tools or an isolated forecast worker.

All historical data MUST be supplied by the caller (via OpenAlgo
history_service). This runner never fetches data from nselib or
any external source.
"""
from typing import Any, Dict, List, Optional
import pandas as pd

from .lstm import LSTMForecastModel
from .bilstm import BiLSTMForecastModel
from .gru import GRUForecastModel
from .cnn_lstm import CNNLSTMForecastModel


def run_forecast(
    df: pd.DataFrame,
    model_name: str = "LSTM",
    time_step: int = 10,
    units: int = 64
) -> Dict[str, Any]:
    """
    Run a single forecasting model on broker-sourced data.

    Parameters
    ----------
    df : pd.DataFrame
        Historical OHLCV data with at least columns ['close', 'high', 'low'].
        Must be fetched from the connected broker via OpenAlgo history_service.
    model_name : str
        One of: 'LSTM', 'BiLSTM', 'GRU', 'CNN-LSTM'
    time_step : int
        Lookback window size.
    units : int
        Number of RNN units.

    Returns
    -------
    dict
        {
            'model': model_name,
            'rmse': float,
            'status': 'ok' | 'error',
            'message': str (if error)
        }
    """
    model_map = {
        'LSTM': LSTMForecastModel,
        'BiLSTM': BiLSTMForecastModel,
        'GRU': GRUForecastModel,
        'CNN-LSTM': CNNLSTMForecastModel,
    }

    if model_name not in model_map:
        return {'status': 'error', 'message': f'Unknown model: {model_name}'}

    try:
        model_cls = model_map[model_name]
        model = model_cls(time_step=time_step, units=units)
        rmse = model.run(df)
        return {'model': model_name, 'rmse': rmse, 'status': 'ok'}
    except Exception as e:
        return {'status': 'error', 'message': str(e)}


def run_all_models(
    df: pd.DataFrame,
    time_step: int = 10,
    units: int = 64
) -> List[Dict[str, Any]]:
    """
    Run all four forecasting models and return RMSE comparison.
    Useful for "Run All & Compare" functionality.
    """
    results = []
    for name in ['LSTM', 'BiLSTM', 'GRU', 'CNN-LSTM']:
        res = run_forecast(df, model_name=name, time_step=time_step, units=units)
        results.append(res)
    return results
