"""Round-trip best option evaluator combining DuckDB pairing with leg price signals."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import pandas as pd

from flytracker.db.analytics import FlightAnalytics
from flytracker.ml.predictor import PricePredictor
from flytracker.models.domain import PredictionResult, RoundTripOption, RouteConfig, SignalAction
from flytracker.providers.base import resolve_airline_codes


def _safe_float(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return None
    return float(val)


def _safe_int(val: Any) -> int | None:
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return None
    return int(val)


def _to_py_datetime(val: Any) -> datetime:
    if isinstance(val, datetime):
        return val
    return pd.to_datetime(val, utc=True).to_pydatetime()


def _decide_combined_signal(
    *,
    total_price: float,
    currency: str,
    stay_days: int,
    rank: int,
    total_options: int,
    dbd: float,
    target_max_price: float | None,
    out_pred: PredictionResult | None,
    ret_pred: PredictionResult | None,
    pred_q10: float | None,
    pred_q50: float | None,
    model_source: str,
) -> tuple[SignalAction, float, str]:
    """Compute actionable BUY_NOW / WATCH / WAIT recommendation for a round-trip pair."""
    out_action = out_pred.action if out_pred else None
    ret_action = ret_pred.action if ret_pred else None
    out_seats = out_pred.remaining_seats if out_pred else None
    ret_seats = ret_pred.remaining_seats if ret_pred else None
    low_seats = (out_seats is not None and out_seats <= 2) or (
        ret_seats is not None and ret_seats <= 2
    )

    rank_note = f"#{rank} of {total_options} valid {stay_days}d options"

    if target_max_price is not None and total_price <= target_max_price:
        return (
            SignalAction.BUY_NOW,
            0.94,
            f"Combined fare ({total_price:.0f} {currency}) met target ({target_max_price:.0f}); {rank_note}.",
        )

    if model_source == "lightgbm" and pred_q10 is not None and total_price <= pred_q10 * 1.05:
        return (
            SignalAction.BUY_NOW,
            0.88,
            (
                f"Combined fare ({total_price:.0f} {currency}) is near predicted P10 floor "
                f"({pred_q10:.0f}); {rank_note}."
            ),
        )

    if (out_action == SignalAction.BUY_NOW and ret_action == SignalAction.BUY_NOW) or (
        low_seats
        and (out_action == SignalAction.BUY_NOW or ret_action == SignalAction.BUY_NOW)
        and out_action != SignalAction.WAIT
        and ret_action != SignalAction.WAIT
    ):
        return (
            SignalAction.BUY_NOW,
            0.85,
            (
                f"Strong combined buy signal (legs: {out_action.value if out_action else '?'}/"
                f"{ret_action.value if ret_action else '?'}); {rank_note}."
            ),
        )

    if (
        total_options >= 5
        and rank == 1
        and (out_action == SignalAction.BUY_NOW or ret_action == SignalAction.BUY_NOW)
        and out_action != SignalAction.WAIT
        and ret_action != SignalAction.WAIT
    ):
        return (
            SignalAction.BUY_NOW,
            0.80,
            f"Cheapest valid trip in period ({total_price:.0f} {currency}) with favorable leg timing; {rank_note}.",
        )

    if (out_action == SignalAction.WAIT and ret_action == SignalAction.WAIT) or (
        pred_q50 is not None and total_price > pred_q50 * 1.12 and dbd > 14
    ):
        extra = f" vs. predicted median {pred_q50:.0f}" if pred_q50 is not None else ""
        return (
            SignalAction.WAIT,
            0.78,
            f"Combined fare ({total_price:.0f} {currency}) is elevated{extra} with {dbd:.0f}d remaining; {rank_note}.",
        )

    return (
        SignalAction.WATCH,
        0.65,
        (
            f"Monitoring round-trip bundle ({total_price:.0f} {currency}, legs: "
            f"{out_action.value if out_action else 'N/A'}/"
            f"{ret_action.value if ret_action else 'N/A'}); {rank_note}."
        ),
    )


def evaluate_round_trip_options(
    analytics: FlightAnalytics,
    predictor: PricePredictor,
    *,
    route: RouteConfig | None = None,
    origin_iata: str | None = None,
    destination_iata: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    min_stay_days: int | None = None,
    max_stay_days: int | None = None,
    currency: str | None = None,
    target_max_price: float | None = None,
    allowed_airlines: list[str] | None = None,
    default_airline_codes: list[str] | None = None,
    upcoming_only: bool = True,
    sort_by: str = "total_price",
    top_n: int | None = None,
) -> list[RoundTripOption]:
    """Find, score, and rank the best round-trip ticket combinations for a period and stay range."""
    if route is not None:
        if not route.is_round_trip:
            raise ValueError("evaluate_round_trip_options requires a round-trip RouteConfig")
        origin = origin_iata or route.origin_iata
        dest = destination_iata or route.destination_iata
        d_from = date_from or route.date_from
        d_to = date_to or route.date_to
        min_d = min_stay_days if min_stay_days is not None else route.min_stay_days
        max_d = max_stay_days if max_stay_days is not None else route.max_stay_days
        curr = currency or route.currency
        target = target_max_price if target_max_price is not None else route.target_max_price
        airlines = (
            allowed_airlines
            if allowed_airlines is not None
            else resolve_airline_codes(route.airline, default_airline_codes or ["W6", "W4", "W9"])
        )
        route_id = route.id
    else:
        if not (origin_iata and destination_iata and date_from and date_to):
            raise ValueError(
                "Provide either a round-trip route or origin_iata, destination_iata, date_from, date_to"
            )
        if min_stay_days is None or max_stay_days is None:
            raise ValueError("min_stay_days and max_stay_days are required")
        origin = origin_iata
        dest = destination_iata
        d_from = date_from
        d_to = date_to
        min_d = min_stay_days
        max_d = max_stay_days
        curr = currency
        target = target_max_price
        airlines = allowed_airlines
        route_id = None

    assert min_d is not None and max_d is not None

    pairs_df = analytics.find_round_trip_options(
        origin_iata=origin,
        destination_iata=dest,
        date_from=d_from,
        date_to=d_to,
        min_stay_days=min_d,
        max_stay_days=max_d,
        currency=curr,
        allowed_airlines=airlines,
        upcoming_only=upcoming_only,
    )
    if pairs_df.empty:
        return []

    flight_ids = sorted(
        {
            *[int(v) for v in pairs_df["outbound_flight_id"].unique()],
            *[int(v) for v in pairs_df["return_flight_id"].unique()],
        }
    )
    leg_preds = predictor.predict_flights(analytics=analytics, routes=[], flight_ids=flight_ids)
    pred_map: dict[int, PredictionResult] = {p.flight_id: p for p in leg_preds}

    total_options = len(pairs_df)
    options: list[RoundTripOption] = []

    for rank_idx, (_, row) in enumerate(pairs_df.iterrows(), start=1):
        out_id = int(row["outbound_flight_id"])
        ret_id = int(row["return_flight_id"])
        out_pred = pred_map.get(out_id)
        ret_pred = pred_map.get(ret_id)

        pred_q10 = (
            round(out_pred.predicted_q10 + ret_pred.predicted_q10, 2)
            if out_pred
            and ret_pred
            and out_pred.predicted_q10 is not None
            and ret_pred.predicted_q10 is not None
            else None
        )
        pred_q50 = (
            round(out_pred.predicted_q50 + ret_pred.predicted_q50, 2)
            if out_pred
            and ret_pred
            and out_pred.predicted_q50 is not None
            and ret_pred.predicted_q50 is not None
            else None
        )
        pred_q90 = (
            round(out_pred.predicted_q90 + ret_pred.predicted_q90, 2)
            if out_pred
            and ret_pred
            and out_pred.predicted_q90 is not None
            and ret_pred.predicted_q90 is not None
            else None
        )

        model_source = (
            "lightgbm"
            if out_pred
            and ret_pred
            and out_pred.model_source == "lightgbm"
            and ret_pred.model_source == "lightgbm"
            else "heuristic"
        )

        hbd = float(row["outbound_hbd"])
        total_price = float(row["total_price"])
        stay_days = int(row["stay_days"])
        row_currency = str(row["currency"])

        action, confidence, reason = _decide_combined_signal(
            total_price=total_price,
            currency=row_currency,
            stay_days=stay_days,
            rank=rank_idx,
            total_options=total_options,
            dbd=hbd / 24.0,
            target_max_price=target,
            out_pred=out_pred,
            ret_pred=ret_pred,
            pred_q10=pred_q10,
            pred_q50=pred_q50,
            model_source=model_source,
        )

        options.append(
            RoundTripOption(
                route_id=route_id,
                rank=rank_idx,
                origin_iata=str(row["origin_iata"]),
                destination_iata=str(row["destination_iata"]),
                currency=row_currency,
                outbound_flight_id=out_id,
                outbound_airline=str(row["outbound_airline"]),
                outbound_flight_number=str(row["outbound_flight_number"]),
                outbound_departure_dt=_to_py_datetime(row["outbound_departure_dt"]),
                outbound_arrival_dt=_to_py_datetime(row["outbound_arrival_dt"]),
                outbound_price=float(row["outbound_price"]),
                outbound_wdc_price=_safe_float(row["outbound_wdc_price"]),
                outbound_remaining_seats=_safe_int(row["outbound_remaining_seats"]),
                outbound_source_provider=str(row["outbound_source_provider"]),
                outbound_action=out_pred.action if out_pred else None,
                return_flight_id=ret_id,
                return_airline=str(row["return_airline"]),
                return_flight_number=str(row["return_flight_number"]),
                return_departure_dt=_to_py_datetime(row["return_departure_dt"]),
                return_arrival_dt=_to_py_datetime(row["return_arrival_dt"]),
                return_price=float(row["return_price"]),
                return_wdc_price=_safe_float(row["return_wdc_price"]),
                return_remaining_seats=_safe_int(row["return_remaining_seats"]),
                return_source_provider=str(row["return_source_provider"]),
                return_action=ret_pred.action if ret_pred else None,
                stay_days=stay_days,
                stay_hours=max(0.0, float(row["stay_hours"])),
                total_price=total_price,
                total_wdc_price=_safe_float(row["total_wdc_price"]),
                price_per_day=float(row["price_per_day"]),
                hours_before_departure=max(0.0, hbd),
                predicted_total_q10=pred_q10,
                predicted_total_q50=pred_q50,
                predicted_total_q90=pred_q90,
                action=action,
                confidence=confidence,
                reason=reason,
                model_source=model_source,
            )
        )

    if sort_by == "price_per_day":
        options.sort(key=lambda o: (o.price_per_day, o.total_price, o.outbound_departure_dt))
    elif sort_by == "departure":
        options.sort(key=lambda o: (o.outbound_departure_dt, o.total_price))
    else:
        options.sort(key=lambda o: (o.total_price, o.stay_days, o.outbound_departure_dt))

    if top_n is not None and top_n > 0:
        return options[:top_n]
    return options
