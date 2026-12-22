"""
Deep-learning forecast research toolkit for OpenAlgo Agent.

Exposes LSTM / BiLSTM / GRU / CNN-LSTM forecasting as a read-only
research capability. All historical data comes exclusively from the
connected broker via OpenAlgo history_service — never from nselib.

This toolkit is intentionally read-only and never participates in
order flows. It is offered on chat surfaces so the model can answer
research questions about any instrument (NSE or BSE).
"""
from __future__ import annotations

from typing import Any

import pandas as pd
from agno.exceptions import RetryAgentRun

from services.agent.prompts import wrap_tool_result
from services.agent.tools.base import OpenAlgoToolkit
from services.history_service import get_history
from services.forecast.runner import (
    run_forecast,
    run_all_models,
    get_best_model,
)
from utils.logging import get_logger

logger = get_logger(__name__)


class ForecastToolkit(OpenAlgoToolkit):
    """
    Deep-learning price forecasting toolkit.

    Provides three tool slots:
    - forecast_symbol: single model or auto-selected best model
    - forecast_compare: run all four models and compare RMSE
    - forecast_best: automatically pick the lowest-RMSE model

    Every call fetches fresh broker history (via get_history) so the
    forecast always reflects the authenticated user's connected broker.
    """

    def __init__(self, context):
        super().__init__(
            context,
            name="forecast",
            tools=[
                self.forecast_symbol,
                self.forecast_compare,
                self.forecast_best,
            ],
            # No confirmation required — this is purely read-only research
        )

    # ------------------------------------------------------------------
    # Internal helper: fetch broker history and return a clean DataFrame
    # ------------------------------------------------------------------
    def _fetch_history(
        self,
        symbol: str,
        exchange: str,
        interval: str = "D",
        lookback_days: int = 500,
    ) -> pd.DataFrame:
        """
        Fetch historical candles for the given symbol from the broker
        the current user is authenticated with.
        """
        # Normalise interval to OpenAlgo form (D, 1m, 5m, ...)
        interval = interval.upper().replace("1D", "D").replace("DAY", "D")

        # Use the same lookback logic as indicators/market tools
        start = (pd.Timestamp.now() - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        end = pd.Timestamp.now().strftime("%Y-%m-%d")

        try:
            candles = get_history(
                symbol=symbol,
                exchange=exchange,
                interval=interval,
                start_date=start,
                end_date=end,
            )
        except Exception as exc:
            logger.warning("Forecast history fetch failed for %s:%s: %s", symbol, exchange, exc)
            raise RetryAgentRun(f"Unable to fetch broker history for {symbol} ({exchange})") from exc

        if not candles or "data" not in candles or not candles["data"]:
            raise RetryAgentRun(f"No historical data returned by broker for {symbol} ({exchange})")

        df = pd.DataFrame(candles["data"])
        if df.empty or "close" not in df.columns:
            raise RetryAgentRun(f"Insufficient OHLC data for {symbol} ({exchange})")

        # Ensure numeric types (broker responses are often strings)
        for col in ("open", "high", "low", "close", "volume"):
            if col in df.columns:
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.replace(",", "", regex=False),
                    errors="coerce",
                )
        df = df.dropna(subset=["close", "high", "low"])
        return df

    # ------------------------------------------------------------------
    # Public tools exposed to the model
    # ------------------------------------------------------------------
    def forecast_symbol(
        self,
        symbol: str,
        exchange: str,
        model: str = "auto",
        interval: str = "D",
        lookback_days: int = 500,
    ) -> str:
        """
        Generate a deep-learning price forecast for one instrument.

        Uses broker-sourced historical data only. Supports NSE and BSE.
        When model="auto" (default) the system automatically selects the
        best architecture based on recent market regime.

        Args:
            symbol: Trading symbol, e.g. RELIANCE or TCS.
            exchange: Exchange code. One of NSE, BSE.
            model: One of LSTM, BiLSTM, GRU, CNN-LSTM, or "auto" (default).
            interval: Candle interval (D, 1m, 5m, 15m, 30m, 1h). Default D.
            lookback_days: How many calendar days of history to fetch. Default 500.

        Returns:
            JSON with model name, RMSE, detected regime, and whether a cached
            model was used. Never returns order recommendations.
        """
        try:
            df = self._fetch_history(symbol, exchange, interval, lookback_days)

            if model.lower() == "auto":
                result = get_best_model(df, symbol=symbol, exchange=exchange)
            else:
                result = run_forecast(
                    df,
                    symbol=symbol,
                    exchange=exchange,
                    model_name=model.upper(),
                )

            result.update({
                "symbol": symbol,
                "exchange": exchange,
                "interval": interval,
                "data_source": "broker",
            })
            return self.to_json(result)

        except RetryAgentRun:
            raise
        except Exception as exc:
            logger.exception("forecast_symbol failed")
            return wrap_tool_result({"error": str(exc)})

    def forecast_compare(
        self,
        symbol: str,
        exchange: str,
        interval: str = "D",
        lookback_days: int = 500,
    ) -> str:
        """
        Run all four deep-learning models (LSTM, BiLSTM, GRU, CNN-LSTM)
        on the same broker data and return a comparison table.

        Useful when the operator wants to see which architecture performs
        best for a particular instrument and timeframe.

        Args:
            symbol: Trading symbol.
            exchange: NSE or BSE.
            interval: Candle interval.
            lookback_days: History window in days.

        Returns:
            JSON array with one entry per model containing RMSE and status.
        """
        try:
            df = self._fetch_history(symbol, exchange, interval, lookback_days)
            results = run_all_models(df, symbol=symbol, exchange=exchange)
            for r in results:
                r.update({"symbol": symbol, "exchange": exchange})
            return self.to_json({"symbol": symbol, "exchange": exchange, "results": results})

        except RetryAgentRun:
            raise
        except Exception as exc:
            logger.exception("forecast_compare failed")
            return wrap_tool_result({"error": str(exc)})

    def forecast_best(
        self,
        symbol: str,
        exchange: str,
        interval: str = "D",
        lookback_days: int = 500,
    ) -> str:
        """
        Automatically select and return the single best deep-learning
        forecast model for the given instrument (lowest walk-forward RMSE).

        This is the recommended entry point for most research questions.

        Args:
            symbol: Trading symbol.
            exchange: NSE or BSE.
            interval: Candle interval.
            lookback_days: History window.

        Returns:
            JSON describing the winning model, its RMSE, and regime.
        """
        try:
            df = self._fetch_history(symbol, exchange, interval, lookback_days)
            best = get_best_model(df, symbol=symbol, exchange=exchange)
            best.update({
                "symbol": symbol,
                "exchange": exchange,
                "interval": interval,
                "data_source": "broker",
            })
            return self.to_json(best)

        except RetryAgentRun:
            raise
        except Exception as exc:
            logger.exception("forecast_best failed")
            return wrap_tool_result({"error": str(exc)})
