"""Cold-start statistical heuristics for actionable Buy/Wait signals from Day 1."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from flytracker.models.domain import PredictionResult, SignalAction


def _safe_float(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def evaluate_cold_start(
    row: dict[str, Any] | pd.Series,
    target_max_price: float | None = None,
) -> PredictionResult:
    """Produce a Buy/Watch/Wait signal when insufficient history exists for LightGBM."""
    current_price = float(row["regular_price"])
    wdc_price = _safe_float(row.get("wdc_price"))
    remaining_seats = _safe_int(row.get("remaining_seats"))
    hbd = float(row.get("hours_before_departure", 0.0))
    dbd = hbd / 24.0

    route_p15 = _safe_float(row.get("route_p15_price"))
    route_median = _safe_float(row.get("route_median_price"))
    route_p75 = _safe_float(row.get("route_p75_price"))
    route_z = _safe_float(row.get("route_price_zscore")) or 0.0
    route_obs = _safe_int(row.get("route_obs_count")) or 1

    reasons: list[str] = []
    action = SignalAction.WATCH
    confidence = 0.50

    # Rule 1: Explicit user target price met
    if target_max_price is not None and current_price <= target_max_price:
        action = SignalAction.BUY_NOW
        confidence = 0.88
        reasons.append(
            f"Price ({current_price:.0f} {row['currency']}) is at or below your target ({target_max_price:.0f})."
        )

    # Rule 2: Fare bucket exhaustion (Wizz Direct remaining seats indicator)
    elif remaining_seats is not None and remaining_seats <= 3 and dbd <= 45:
        action = SignalAction.BUY_NOW
        confidence = 0.82
        reasons.append(
            f"Only {remaining_seats} seat(s) left at this fare tier ({dbd:.0f}d before departure); price jump likely."
        )

    # Rule 3: Bottom 15th percentile of observed route history
    elif route_obs >= 5 and route_p15 is not None and current_price <= route_p15 * 1.02:
        action = SignalAction.BUY_NOW
        confidence = 0.76
        reasons.append(
            f"Fare is in the bottom 15% of observed history for this route (P15={route_p15:.0f})."
        )

    # Rule 4: Last-minute window (< 7 days) — fares rarely drop further on LCCs
    elif dbd <= 7:
        action = SignalAction.BUY_NOW
        confidence = 0.72
        reasons.append(
            f"Departure is within {dbd:.1f} days; low-cost carrier fares typically rise steeply from here."
        )

    # Rule 5: Overpriced with plenty of time before departure
    elif dbd > 21 and route_obs >= 5 and (
        route_z >= 0.5 or (route_median is not None and current_price >= route_median * 1.15)
    ):
        action = SignalAction.WAIT
        confidence = 0.74
        reasons.append(
            f"Price is above route median ({route_median:.0f}) with {dbd:.0f} days left; wait for a dip."
        )

    else:
        action = SignalAction.WATCH
        confidence = 0.55
        reasons.append(
            f"Monitoring trajectory ({route_obs} route obs, {dbd:.0f}d before departure)."
        )

    dep_dt = row["departure_dt"]
    if not isinstance(dep_dt, datetime):
        dep_dt = pd.to_datetime(dep_dt, utc=True).to_pydatetime()

    return PredictionResult(
        flight_id=int(row["flight_id"]),
        flight_number=str(row["flight_number"]),
        origin_iata=str(row["origin_iata"]),
        destination_iata=str(row["destination_iata"]),
        departure_dt=dep_dt,
        current_price=current_price,
        wdc_price=wdc_price,
        currency=str(row["currency"]),
        remaining_seats=remaining_seats,
        hours_before_departure=hbd,
        predicted_q10=route_p15,
        predicted_q50=route_median,
        predicted_q90=route_p75,
        action=action,
        confidence=confidence,
        reason=" ".join(reasons),
        model_source="heuristic",
    )

