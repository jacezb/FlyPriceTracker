"""Official API Provider #2: Kiwi.com Tequila REST API integration."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import httpx

from flytracker.config import ProviderMode, Settings
from flytracker.models.domain import FlightQuote, RouteConfig, utc_now
from flytracker.providers.base import ProviderError, resolve_airline_codes

logger = logging.getLogger(__name__)

KIWI_SEARCH_ENDPOINT = "https://api.tequila.kiwi.com/v2/search"


def _parse_iso_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def parse_kiwi_response(
    payload: dict[str, Any],
    currency: str,
    allowed_airlines: list[str] | None = None,
    scraped_at: datetime | None = None,
) -> list[FlightQuote]:
    """Normalize Kiwi Tequila /v2/search JSON payload into FlightQuote objects."""
    timestamp = scraped_at or utc_now()
    quotes: list[FlightQuote] = []
    allowed = {c.upper() for c in allowed_airlines} if allowed_airlines else None

    for item in payload.get("data") or []:
        price = item.get("price")
        segments = item.get("route") or []
        if price is None or len(segments) != 1:
            continue

        seg = segments[0]
        carrier = str(seg.get("airline") or "").strip().upper()
        flight_no_num = str(seg.get("flight_no") or "").strip()
        if not (carrier and flight_no_num):
            continue
        if allowed and carrier not in allowed:
            continue

        flight_number = f"{carrier}{flight_no_num}"
        origin = str(seg.get("flyFrom") or item.get("flyFrom") or "").upper()
        dest = str(seg.get("flyTo") or item.get("flyTo") or "").upper()
        dep_raw = seg.get("utc_departure") or item.get("utc_departure")
        arr_raw = seg.get("utc_arrival") or item.get("utc_arrival")
        if not (origin and dest and dep_raw and arr_raw):
            continue

        avail = item.get("availability") or {}
        seats = avail.get("seats")
        remaining_seats = int(seats) if isinstance(seats, int) and seats >= 0 else None

        try:
            quotes.append(
                FlightQuote(
                    airline=carrier,
                    flight_number=flight_number,
                    origin_iata=origin,
                    destination_iata=dest,
                    departure_dt=_parse_iso_utc(str(dep_raw)),
                    arrival_dt=_parse_iso_utc(str(arr_raw)),
                    regular_price=float(price),
                    wdc_price=None,
                    currency=str(payload.get("currency") or currency).upper(),
                    remaining_seats=remaining_seats,
                    fare_class=seg.get("fare_category"),
                    is_promo_active=False,
                    source_provider=ProviderMode.KIWI.value,
                    scraped_at=timestamp,
                )
            )
        except (ValueError, TypeError, KeyError) as exc:  # pragma: no cover
            logger.debug("Skipping malformed Kiwi itinerary %s: %s", flight_number, exc)

    return quotes


class KiwiTequilaProvider:
    """Queries Kiwi.com Tequila API across an entire date range in a single HTTP request."""

    name = ProviderMode.KIWI.value

    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self._external_client = client

    async def fetch_quotes(self, route: RouteConfig) -> list[FlightQuote]:
        if not self.settings.kiwi_api_key:
            raise ProviderError(
                "KIWI_API_KEY is not configured. Set it in .env or Modal Secrets."
            )

        airlines = resolve_airline_codes(route.airline, self.settings.airline_codes)
        today = utc_now().date()
        effective_from = max(route.date_from, today)
        if effective_from > route.date_to:
            return []

        params: dict[str, Any] = {
            "fly_from": route.origin_iata,
            "fly_to": route.destination_iata,
            "date_from": effective_from.strftime("%d/%m/%Y"),
            "date_to": route.date_to.strftime("%d/%m/%Y"),
            "curr": route.currency,
            "max_stopovers": 0,
            "one_for_city": 0,
            "one_per_date": 0,
            "limit": 200,
        }
        if airlines:
            params["select_airlines"] = ",".join(airlines)
            params["select_airlines_exclude"] = "false"

        headers = {"apikey": self.settings.kiwi_api_key}

        if self._external_client is not None:
            response = await self._external_client.get(
                KIWI_SEARCH_ENDPOINT, params=params, headers=headers
            )
        else:
            async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
                response = await client.get(KIWI_SEARCH_ENDPOINT, params=params, headers=headers)

        if response.status_code != 200:
            raise ProviderError(
                f"Kiwi Tequila HTTP {response.status_code} for {route.origin_iata}->{route.destination_iata}: "
                f"{response.text[:250]}"
            )

        return parse_kiwi_response(
            payload=response.json(),
            currency=route.currency,
            allowed_airlines=airlines or None,
        )
