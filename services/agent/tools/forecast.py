"""
Forecast research tool for OpenAlgo Agent / TradingAgents.

This tool exposes the deep-learning forecasting capability as a
read-only research tool. It MUST be called only through the research
path and never from order execution flows.

All historical data is fetched exclusively from the connected broker
via OpenAlgo's history_service. No nselib or external data sources
are used.
"""
from typing import Any, Dict, Optional
import pandas as pd

from services.history_service import get_history_with_auth
from services.forecast.runner import run_forecast, run_all_models


def forecast_stock(
    symbol: str,
    exchange: str,
    broker: str,
    auth_token: str,
    feed_token: Optional[str] = None,
    horizon: int = 5,
    model: str = "LSTM",
    interval: str = "1d",
    lookback_days: int = 500
) -> Dict[str, Any]:
    """
    Generate a deep-learning price forecast for a symbol using
    broker-sourced historical data.

    This is a read-only research tool. It does not place orders.

    Parameters
    ----------
    symbol : str
        Trading symbol (e.g., RELIANCE)
    exchange : str
        Exchange: 'NSE' or 'BSE'
    broker : str
        Broker name (e.g., 'zerodha', 'upstox')
    auth_token : str
        Auth token for the broker
    feed_token : str, optional
        Feed token if required by broker
    horizon : int
        Forecast horizon in days (default 5)
    model : str
        One of: 'LSTM', 'BiLSTM', 'GRU', 'CNN-LSTM', 'RunAll'
    interval : str
        Data interval (default '1d')
    lookback_days : int
        Number of historical days to fetch

    Returns
    -------
    dict
        Structured forecast result or error status.
    """
    # 1. Fetch historical data from the connected broker only
    #    (this is the critical architectural constraint)
    success, data, status_code = get_history_with_auth(
        auth_token=auth_token,
        feed_token=feed_token,
        broker=broker,
        symbol=symbol,
        exchange=exchange,
        interval=interval,
        start_date=(pd.Timestamp.now() - pd.Timedelta(days=lookback_days)).strftime('%Y-%m-%d'),
        end_date=pd.Timestamp.now().strftime('%Y-%m-%d')
    )

    if not success or 'data' not in data:
        return {
            'status': 'unavailable',
            'message': f'Unable to fetch broker history: {data.get("message", "unknown error")}',
            'exchange': exchange
        }

    # Convert broker response to DataFrame
    df = pd.DataFrame(data['data'])
    if df.empty or 'close' not in df.columns:
        return {
            'status': 'unavailable',
            'message': 'Insufficient historical data from broker',
            'exchange': exchange
        }

    # 2. Run the forecasting model(s)
    if model.upper() == 'RUNALL':
        results = run_all_models(df)
        return {
            'status': 'ok',
            'symbol': symbol,
            'exchange': exchange,
            'model': 'RunAll',
            'results': results,
            'horizon': horizon,
            'data_source': f'broker:{broker}'
        }
    else:
        result = run_forecast(df, model_name=model)
        result.update({
            'symbol': symbol,
            'exchange': exchange,
            'horizon': horizon,
            'data_source': f'broker:{broker}'
        })
        return result
