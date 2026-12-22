"""
Forecast service package for OpenAlgo.

Ports the deep-learning forecasting logic from NSE-Neuron while
ensuring all historical data comes exclusively from the connected broker
via OpenAlgo's history_service. Supports both NSE and BSE equities.

This package contains the model implementations and core forecasting logic.
It is intended to be invoked by the research tool layer or an isolated
forecast worker process.
"""
