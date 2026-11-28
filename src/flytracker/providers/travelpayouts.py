"""Official Free API Provider: Travelpayouts / Aviasales Data API v3 (`prices_for_dates`)."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx

from flytracker.config import ProviderMode, Settings
from flytracker.models.domain import FlightQuote, RouteConfig, utc_now
from flytracker.providers.base import ProviderError, resolve_airline_codes

logger = logging.getLogger(__name__)

TRAVELPAYOUTS_ENDPOINT = "https://api.travelpayouts.com/aviasales/v3/prices_for_dates"


def _iter_months(date_from: date, date_to: date) -> list[str]:
    """Return sorted unique `YYYY-MM` month strings spanning [date_from, date_to]."""
    months: list[str] = []
    year, month = date_from.year, date_from.month
    while (year, month) <= (date_to.year, date_to.month):
        months.append(f"{year:04d}-{month:02d}")
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return months


def _parse_tp_dt(raw: str) -> datetime:
    cleaned = raw.strip()
    if len(cleaned) == 10:
        return datetime.strptime(cleaned, "%Y-%m-%d").replace(tzinfo=UTC)
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def parse_travelpayouts_response(
    payload: dict[str, Any],
    currency: str,
    date_from: date | None = None,
    date_to: date | None = None,
    allowed_airlines: list[str] | None = None,
    scraped_at: datetime | None = None,
) -> list[FlightQuote]:
    """Normalize Travelpayouts `/aviasales/v3/prices_for_dates` JSON into FlightQuote objects."""
    if payload.get("success") is False:
        raise ProviderError(f"Travelpayouts API error: {payload.get('error')}")

    timestamp = scraped_at or utc_now()
    quotes: list[FlightQuote] = []
    allowed = {c.upper() for c in allowed_airlines} if allowed_airlines else None
    resolved_currency = str(payload.get("currency") or currency).upper()

    for item in payload.get("data") or []:
        # Support both v3 (`price`, `transfers`) and legacy (`value`, `number_of_changes`) keys
        raw_price = item.get("price") if item.get("price") is not None else item.get("value")
        if raw_price is None or float(raw_price) <= 0:
            continue

        transfers = (
            item.get("transfers")
            if item.get("transfers") is not None
            else item.get("number_of_changes", 0)
        )
        if int(transfers) > 0:
            continue

        carrier = str(item.get("airline") or "").strip().upper()
        if not carrier:
            continue
        if allowed and carrier not in allowed:
            continue

        dep_raw = item.get("departure_at") or item.get("depart_date")
        if not dep_raw:
            continue
        dep_dt = _parse_tp_dt(str(dep_raw))

        if date_from is not None and dep_dt.date() < date_from:
            continue
        if date_to is not None and dep_dt.date() > date_to:
            continue

        duration_min = item.get("duration_to") or item.get("duration") or 120
        try:
            arr_dt = dep_dt + timedelta(minutes=max(30, int(duration_min)))
        except (TypeError, ValueError):
            arr_dt = dep_dt + timedelta(hours=2)

        origin = str(item.get("origin_airport") or item.get("origin") or "").strip().upper()
        dest = str(item.get("destination_airport") or item.get("destination") or "").strip().upper()
        if len(origin) != 3 or len(dest) != 3:
            continue

        raw_num = str(item.get("flight_number") or "").strip().upper().replace(" ", "")
        if raw_num:
            flight_number = raw_num if raw_num.startswith(carrier) else f"{carrier}{raw_num}"
        else:
            flight_number = f"{carrier}{origin}{dest}{dep_dt.strftime('%H%M')}"

        try:
            quotes.append(
                FlightQuote(
                    airline=carrier,
                    flight_number=flight_number,
                    origin_iata=origin,
                    destination_iata=dest,
                    departure_dt=dep_dt,
                    arrival_dt=arr_dt,
                    regular_price=float(raw_price),
                    wdc_price=None,
                    currency=resolved_currency,
                    remaining_seats=None,
                    fare_class="ECONOMY",
                    is_promo_active=False,
                    source_provider=ProviderMode.TRAVELPAYOUTS.value,
                    scraped_at=timestamp,
                )
            )
        except (ValueError, TypeError, KeyError) as exc:  # pragma: no cover
            logger.debug("Skipping malformed Travelpayouts row %s: %s", flight_number, exc)

    return quotes


class TravelpayoutsProvider:
    """Official free Travelpayouts Data API v3 provider (1 request per month, zero anti-bot)."""

    name = ProviderMode.TRAVELPAYOUTS.value

    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self._external_client = client

    async def _fetch_month(
        self,
        client: httpx.AsyncClient,
        route: RouteConfig,
        month_str: str,
        effective_from: date,
        airlines: list[str],
    ) -> list[FlightQuote]:
        params: dict[str, Any] = {
            "origin": route.origin_iata,
            "destination": route.destination_iata,
            "departure_at": month_str,
            "one_way": "true",
            "direct": "true",
            "unique": "false",
            "sorting": "price",
            "limit": 1000,
            "currency": route.currency.lower(),
            "market": self.settings.travelpayouts_market.lower(),
        }
        headers = {"X-Access-Token": str(self.settings.travelpayouts_api_token)}
        response = await client.get(TRAVELPAYOUTS_ENDPOINT, params=params, headers=headers)
        if response.status_code != 200:
            raise ProviderError(
                f"Travelpayouts HTTP {response.status_code} for {route.origin_iata}->{route.destination_iata} "
                f"({month_str}): {response.text[:250]}"
            )
        return parse_travelpayouts_response(
            payload=response.json(),
            currency=route.currency,
            date_from=effective_from,
            date_to=route.date_to,
            allowed_airlines=airlines or None,
        )

    async def fetch_quotes(self, route: RouteConfig) -> list[FlightQuote]:
        """Fetch quotes for all months spanning the route's date window."""
        if not self.settings.travelpayouts_api_token:
            raise ProviderError(
                "TRAVELPAYOUTS_API_TOKEN is not configured. Get a free token at "
                "https://www.travelpayouts.com/ and set it in .env / Modal Secrets."
            )

        airlines = resolve_airline_codes(route.airline, self.settings.airline_codes)
        today = utc_now().date()
        effective_from = max(route.date_from, today)
        if effective_from > route.date_to:
            return []

        months = _iter_months(effective_from, route.date_to)
        quotes: list[FlightQuote] = []

        if self._external_client is not None:
            for month_str in months:
                quotes.extend(
                    await self._fetch_month(
                        self._external_client, route, month_str, effective_from, airlines
                    )
                )
        else:
            async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
                for month_str in months:
                    quotes.extend(
                        await self._fetch_month(client, route, month_str, effective_from, airlines)
                    )

        return quotes
