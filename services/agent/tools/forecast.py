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

import pandas as pd
from agno.exceptions import RetryAgentRun

from services.agent.tools import ToolContext
from services.agent.tools.base import OpenAlgoToolkit
from services.forecast.models import MODEL_NAMES, canonical_model_name
from services.history_service import get_history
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

    def __init__(self, context: ToolContext) -> None:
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
        interval = interval.strip()
        if interval.casefold() in {"d", "1d", "day"}:
            interval = "D"

        # Use the same lookback logic as indicators/market tools
        start = (pd.Timestamp.now() - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        end = pd.Timestamp.now().strftime("%Y-%m-%d")

        response = self.service_call(get_history, symbol, exchange, interval, start, end)
        candles = response.get("data")
        if not isinstance(candles, list) or not candles:
            raise RetryAgentRun(f"No historical data returned by broker for {symbol} ({exchange})")

        df = pd.DataFrame(candles)
        if df.empty or not {"close", "high", "low"}.issubset(df.columns):
            raise RetryAgentRun(f"Insufficient OHLC data for {symbol} ({exchange})")

        # Ensure numeric types (broker responses are often strings)
        for col in ("open", "high", "low", "close", "volume"):
            if col in df.columns:
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.replace(",", "", regex=False),
                    errors="coerce",
                )
        df = df.dropna(subset=["close", "high", "low"])
        if df.empty:
            raise RetryAgentRun(f"Insufficient OHLC data for {symbol} ({exchange})")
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

            from services.forecast.runner import ForecastRequest, get_best_model, run_forecast

            request = ForecastRequest(df, symbol, exchange)
            if isinstance(model, str) and model.strip().casefold() == "auto":
                result = get_best_model(request)
            else:
                model_name = canonical_model_name(model)
                if model_name is None:
                    known = ", ".join((*MODEL_NAMES, "auto"))
                    raise RetryAgentRun(f"Unknown forecast model {model!r}. Use one of: {known}.")
                result = run_forecast(request, model_name=model_name)

            result.update(
                {
                    "symbol": symbol,
                    "exchange": exchange,
                    "interval": interval,
                    "data_source": "broker",
                }
            )
            return self.to_json(result)

        except RetryAgentRun:
            raise
        except Exception:
            logger.exception("forecast_symbol failed")
            return self.wrap_result(
                "forecast_symbol",
                {
                    "ok": False,
                    "error": (
                        "The forecast could not be completed. Try again later; "
                        "if it continues, contact your administrator."
                    ),
                },
            )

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
            from services.forecast.runner import ForecastRequest, run_all_models

            df = self._fetch_history(symbol, exchange, interval, lookback_days)
            results = run_all_models(ForecastRequest(df, symbol, exchange))
            for r in results:
                r.update({"symbol": symbol, "exchange": exchange})
            return self.to_json({"symbol": symbol, "exchange": exchange, "results": results})

        except RetryAgentRun:
            raise
        except Exception:
            logger.exception("forecast_compare failed")
            return self.wrap_result(
                "forecast_compare",
                {
                    "ok": False,
                    "error": (
                        "The forecast comparison could not be completed. Try again later; "
                        "if it continues, contact your administrator."
                    ),
                },
            )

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
            from services.forecast.runner import ForecastRequest, get_best_model

            df = self._fetch_history(symbol, exchange, interval, lookback_days)
            best = get_best_model(ForecastRequest(df, symbol, exchange))
            best.update(
                {
                    "symbol": symbol,
                    "exchange": exchange,
                    "interval": interval,
                    "data_source": "broker",
                }
            )
            return self.to_json(best)

        except RetryAgentRun:
            raise
        except Exception:
            logger.exception("forecast_best failed")
            return self.wrap_result(
                "forecast_best",
                {
                    "ok": False,
                    "error": (
                        "The forecast could not be completed. Try again later; "
                        "if it continues, contact your administrator."
                    ),
                },
            )
