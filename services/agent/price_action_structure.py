"""Heuristic price-action structure derived from OpenAlgo chart candles."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from services.agent.chart_geometry import Bars, Pivot, swing_pivots

IST = ZoneInfo("Asia/Kolkata")
SWING_WIDTH = 3
MAX_EVENTS = 40
MAX_ZONES = 8
ORDER_BLOCK_SEARCH_BARS = 14
FVG_LOOKBACK_BARS = 300


def analyse(bars: Bars, lo: int = 0, hi: int | None = None) -> dict[str, Any]:
    """Derive confirmed structure breaks, order-block candidates and gaps.

    Every label is a candle-pattern heuristic. It is not evidence of institutional
    activity or verified order flow.
    """
    last = len(bars) - 1 if hi is None else min(hi, len(bars) - 1)
    first = max(lo, 0)
    if last - first < SWING_WIDTH * 2:
        return {
            "status": "unavailable",
            "reason": "At least seven candles are required for confirmed swing analysis.",
            "method": "heuristic_price_action_v1",
        }

    highs, lows = swing_pivots(bars, 0, last, left=SWING_WIDTH, right=SWING_WIDTH)
    pivots = sorted(
        (
            (pivot.index + SWING_WIDTH, pivot)
            for pivot in (*highs, *lows)
            if pivot.index + SWING_WIDTH <= last
        ),
        key=lambda item: (item[0], item[1].index),
    )
    events = _structure_events(bars, first, last, pivots)
    return {
        "status": "ok",
        "method": "heuristic_price_action_v1",
        "warning": (
            "These are heuristic candle-pattern labels, not verified institutional activity "
            "or order flow."
        ),
        "bars_analysed": last - first + 1,
        "bias": _bias(events),
        "events": events[-MAX_EVENTS:],
        "order_blocks": _order_blocks(bars, events, last),
        "fair_value_gaps": _fair_value_gaps(bars, first, last),
        "previous_session": _previous_session(bars, last),
    }


def _structure_events(
    bars: Bars,
    first: int,
    last: int,
    pivots: list[tuple[int, Pivot]],
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    active_high: Pivot | None = None
    active_low: Pivot | None = None
    used_high: int | None = None
    used_low: int | None = None
    trend = 0
    pivot_index = 0

    for index in range(first, last + 1):
        while pivot_index < len(pivots) and pivots[pivot_index][0] <= index:
            pivot = pivots[pivot_index][1]
            if pivot.kind == "high":
                active_high = pivot
            else:
                active_low = pivot
            pivot_index += 1

        if (
            active_high is not None
            and active_high.index != used_high
            and bars.closes[index] > active_high.price
            and (
                index == first
                or bars.closes[index - 1] <= active_high.price
                or active_high.index + SWING_WIDTH == index
            )
        ):
            direction = 1
            events.append(_event(bars, index, active_high, direction, trend))
            trend, used_high = direction, active_high.index
        elif (
            active_low is not None
            and active_low.index != used_low
            and bars.closes[index] < active_low.price
            and (
                index == first
                or bars.closes[index - 1] >= active_low.price
                or active_low.index + SWING_WIDTH == index
            )
        ):
            direction = -1
            events.append(_event(bars, index, active_low, direction, trend))
            trend, used_low = direction, active_low.index

    return events


def _event(
    bars: Bars, index: int, pivot: Pivot, direction: int, previous_trend: int
) -> dict[str, Any]:
    return {
        "time": _ist_time(bars.times[index]),
        "type": "CHoCH" if previous_trend == -direction else "BOS",
        "direction": "bullish" if direction > 0 else "bearish",
        "level": round(pivot.price, 4),
        "pivot_time": _ist_time(pivot.time),
        "bar_index": index,
    }


def _order_blocks(bars: Bars, events: list[dict[str, Any]], last: int) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for event in events:
        index = event["bar_index"]
        direction = 1 if event["direction"] == "bullish" else -1
        candle_index = next(
            (
                candidate
                for candidate in range(index - 1, max(index - ORDER_BLOCK_SEARCH_BARS - 1, -1), -1)
                if (
                    bars.closes[candidate] < bars.opens[candidate]
                    if direction > 0
                    else bars.closes[candidate] > bars.opens[candidate]
                )
            ),
            None,
        )
        if candle_index is None:
            continue

        low, high = bars.lows[candle_index], bars.highs[candle_index]
        later = range(index + 1, last + 1)
        tested = any(
            bars.lows[position] <= high if direction > 0 else bars.highs[position] >= low
            for position in later
        )
        broken = any(
            bars.closes[position] < low if direction > 0 else bars.closes[position] > high
            for position in later
        )
        if not broken:
            blocks.append(
                {
                    "direction": event["direction"],
                    "low": round(low, 4),
                    "high": round(high, 4),
                    "formed_at": event["time"],
                    "source_candle_at": _ist_time(bars.times[candle_index]),
                    "tested": tested,
                    "break_type": event["type"],
                }
            )
    return blocks[-MAX_ZONES:]


def _fair_value_gaps(bars: Bars, first: int, last: int) -> list[dict[str, Any]]:
    start = max(first, last - FVG_LOOKBACK_BARS + 1)
    gaps: list[dict[str, Any]] = []
    for index in range(max(start + 2, 2), last + 1):
        direction = 1 if bars.lows[index] > bars.highs[index - 2] else -1
        if direction > 0:
            low, high = bars.highs[index - 2], bars.lows[index]
        elif bars.highs[index] < bars.lows[index - 2]:
            low, high = bars.highs[index], bars.lows[index - 2]
        else:
            continue

        later = range(index + 1, last + 1)
        touched = any(
            bars.lows[position] <= high if direction > 0 else bars.highs[position] >= low
            for position in later
        )
        filled = any(
            bars.lows[position] <= low if direction > 0 else bars.highs[position] >= high
            for position in later
        )
        gaps.append(
            {
                "direction": "bullish" if direction > 0 else "bearish",
                "low": round(low, 4),
                "high": round(high, 4),
                "formed_at": _ist_time(bars.times[index]),
                "status": "filled" if filled else "touched" if touched else "untouched",
            }
        )
    return gaps[-MAX_ZONES:]


def _bias(events: list[dict[str, Any]]) -> str:
    if not events:
        return "neutral"
    return events[-1]["direction"]


def _previous_session(bars: Bars, last: int) -> dict[str, Any]:
    sessions: dict[date, list[int]] = {}
    for index in range(last + 1):
        session = datetime.fromtimestamp(bars.times[index], tz=UTC).astimezone(IST).date()
        sessions.setdefault(session, []).append(index)
    if len(sessions) < 2:
        return {
            "status": "unavailable",
            "reason": "At least two dated trading sessions are required.",
            "sweeps": [],
        }

    previous_indices, current_indices = list(sessions.values())[-2:]
    previous_high = max(bars.highs[index] for index in previous_indices)
    previous_low = min(bars.lows[index] for index in previous_indices)
    current_high = max(bars.highs[index] for index in current_indices)
    current_low = min(bars.lows[index] for index in current_indices)
    current_close = bars.closes[current_indices[-1]]
    current_time = _ist_time(bars.times[current_indices[-1]])
    sweeps: list[dict[str, Any]] = []
    if current_high > previous_high and current_close <= previous_high:
        sweeps.append(
            {
                "type": "prior_high_rejection",
                "level": round(previous_high, 4),
                "time": current_time,
            }
        )
    if current_low < previous_low and current_close >= previous_low:
        sweeps.append(
            {
                "type": "prior_low_reclaim",
                "level": round(previous_low, 4),
                "time": current_time,
            }
        )

    return {
        "status": "ok",
        "high": round(previous_high, 4),
        "low": round(previous_low, 4),
        "close": round(bars.closes[previous_indices[-1]], 4),
        "sweeps": sweeps,
    }


def _ist_time(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=UTC).astimezone(IST).isoformat()
