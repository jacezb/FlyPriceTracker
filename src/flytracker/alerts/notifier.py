"""Notification dispatcher supporting Telegram, Discord, Email, and 80+ Apprise targets."""

from __future__ import annotations

import logging

import apprise

from flytracker.config import Settings
from flytracker.models.domain import PredictionResult, RoundTripOption

logger = logging.getLogger(__name__)


class AlertNotifier:
    """Sends concise flight price buy alerts via configured Apprise URLs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.urls = settings.parsed_alert_urls

    @property
    def is_configured(self) -> bool:
        return len(self.urls) > 0

    @staticmethod
    def format_message(prediction: PredictionResult) -> tuple[str, str]:
        dep_str = prediction.departure_dt.strftime("%Y-%m-%d %H:%M UTC")
        title = (
            f"✈️ {prediction.action.value}: {prediction.origin_iata}→{prediction.destination_iata} "
            f"({prediction.flight_number}) @ {prediction.current_price:.0f} {prediction.currency}"
        )
        lines = [
            f"Flight: {prediction.flight_number} | {prediction.origin_iata} -> {prediction.destination_iata}",
            f"Departure: {dep_str} ({prediction.hours_before_departure / 24.0:.1f} days away)",
            f"Regular Fare: {prediction.current_price:.2f} {prediction.currency}",
        ]
        if prediction.wdc_price is not None:
            lines.append(f"Wizz Discount Club: {prediction.wdc_price:.2f} {prediction.currency}")
        if prediction.remaining_seats is not None:
            lines.append(f"Remaining Seats at Tier: {prediction.remaining_seats}")
        if prediction.predicted_q10 is not None and prediction.predicted_q50 is not None:
            lines.append(
                f"Predicted Floor (P10 / P50): {prediction.predicted_q10:.0f} / "
                f"{prediction.predicted_q50:.0f} {prediction.currency}"
            )
        lines.append(f"Confidence: {prediction.confidence * 100:.0f}% ({prediction.model_source})")
        lines.append(f"Why: {prediction.reason}")
        return title, "\n".join(lines)

    def send_prediction_alert(self, prediction: PredictionResult) -> bool:
        """Dispatch a notification for a BUY_NOW prediction."""
        if not self.is_configured:
            logger.info("No ALERT_URLS configured; skipping external notification for flight %s", prediction.flight_number)
            return False

        apobj = apprise.Apprise()
        for url in self.urls:
            apobj.add(url)

        title, body = self.format_message(prediction)
        ok = bool(apobj.notify(title=title, body=body))
        if not ok:
            logger.warning("Failed to deliver alert for %s via Apprise", prediction.flight_number)
        return ok

    @staticmethod
    def format_round_trip_message(option: RoundTripOption) -> tuple[str, str]:
        """Format a concise round-trip BUY_NOW notification with both legs."""
        out_dep = option.outbound_departure_dt.strftime("%Y-%m-%d %H:%M UTC")
        ret_dep = option.return_departure_dt.strftime("%Y-%m-%d %H:%M UTC")
        title = (
            f"✈️ ROUND-TRIP {option.action.value}: "
            f"{option.origin_iata}↔{option.destination_iata} ({option.stay_days}d) "
            f"@ {option.total_price:.0f} {option.currency}"
        )
        lines = [
            f"Trip: {option.origin_iata} <-> {option.destination_iata} | Stay: {option.stay_days} days (#{option.rank})",
            f"Total Fare: {option.total_price:.2f} {option.currency} ({option.price_per_day:.2f}/day)",
            f"Outbound: {option.outbound_flight_number} on {out_dep} — {option.outbound_price:.2f} {option.currency}",
            f"Return:   {option.return_flight_number} on {ret_dep} — {option.return_price:.2f} {option.currency}",
        ]
        if option.total_wdc_price is not None:
            lines.append(f"Total WDC Fare: {option.total_wdc_price:.2f} {option.currency}")
        if option.predicted_total_q10 is not None and option.predicted_total_q50 is not None:
            lines.append(
                f"Predicted Combined Floor (P10 / P50): {option.predicted_total_q10:.0f} / "
                f"{option.predicted_total_q50:.0f} {option.currency}"
            )
        lines.append(f"Confidence: {option.confidence * 100:.0f}% ({option.model_source})")
        lines.append(f"Why: {option.reason}")
        return title, "\n".join(lines)

    def send_round_trip_alert(self, option: RoundTripOption) -> bool:
        """Dispatch a notification for a BUY_NOW round-trip combination."""
        if not self.is_configured:
            logger.info(
                "No ALERT_URLS configured; skipping external notification for round-trip %s<->%s",
                option.origin_iata,
                option.destination_iata,
            )
            return False

        apobj = apprise.Apprise()
        for url in self.urls:
            apobj.add(url)

        title, body = self.format_round_trip_message(option)
        ok = bool(apobj.notify(title=title, body=body))
        if not ok:
            logger.warning(
                "Failed to deliver round-trip alert for %s/%s via Apprise",
                option.outbound_flight_number,
                option.return_flight_number,
            )
        return ok

