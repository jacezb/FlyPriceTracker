"""Official API Provider #1: SerpApi Google Flights REST integration."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx

from flytracker.config import ProviderMode, Settings
from flytracker.models.domain import FlightQuote, RouteConfig, utc_now
from flytracker.providers.base import ProviderError, resolve_airline_codes

logger = logging.getLogger(__name__)

SERPAPI_ENDPOINT = "https://serpapi.com/search.json"


def _iter_dates(date_from: date, date_to: date) -> list[date]:
    days = (date_to - date_from).days
    return [date_from + timedelta(days=offset) for offset in range(days + 1)]


def _parse_google_dt(raw: str) -> datetime:
    """Parse SerpApi Google Flights timestamp like '2026-12-15 06:25'."""
    cleaned = raw.strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return datetime.fromisoformat(cleaned)


def parse_serpapi_response(
    payload: dict[str, Any],
    currency: str,
    allowed_airlines: list[str] | None = None,
    scraped_at: datetime | None = None,
) -> list[FlightQuote]:
    """Normalize SerpApi Google Flights JSON payload into FlightQuote objects."""
    timestamp = scraped_at or utc_now()
    quotes: list[FlightQuote] = []
    allowed = {c.upper() for c in allowed_airlines} if allowed_airlines else None

    itineraries = [
        *(payload.get("best_flights") or []),
        *(payload.get("other_flights") or []),
    ]

    for itin in itineraries:
        price = itin.get("price")
        legs = itin.get("flights") or []
        if price is None or len(legs) != 1:
            # Track direct single-leg flights for clean airline price trajectories
            continue

        leg = legs[0]
        raw_flight_no = str(leg.get("flight_number") or "").strip().upper().replace(" ", "")
        if not raw_flight_no:
            continue

        carrier = raw_flight_no[:2]
        if allowed and carrier not in allowed:
            continue

        dep_info = leg.get("departure_airport") or {}
        arr_info = leg.get("arrival_airport") or {}
        origin = str(dep_info.get("id") or "").upper()
        dest = str(arr_info.get("id") or "").upper()
        dep_time = dep_info.get("time")
        arr_time = arr_info.get("time")
        if not (origin and dest and dep_time and arr_time):
            continue

        try:
            quote = FlightQuote(
                airline=carrier,
                flight_number=raw_flight_no,
                origin_iata=origin,
                destination_iata=dest,
                departure_dt=_parse_google_dt(str(dep_time)),
                arrival_dt=_parse_google_dt(str(arr_time)),
                regular_price=float(price),
                wdc_price=None,
                currency=currency.upper(),
                remaining_seats=None,
                fare_class=leg.get("travel_class"),
                is_promo_active=False,
                source_provider=ProviderMode.SERPAPI.value,
                scraped_at=timestamp,
            )
            quotes.append(quote)
        except (ValueError, TypeError, KeyError) as exc:  # pragma: no cover - defensive parsing
            logger.debug("Skipping malformed SerpApi leg %s: %s", raw_flight_no, exc)

    return quotes


class SerpApiGoogleFlightsProvider:
    """Queries Google Flights via SerpApi's official REST API (zero browser needed)."""

    name = ProviderMode.SERPAPI.value

    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient | None = None,
        max_concurrency: int = 3,
    ) -> None:
        self.settings = settings
        self._external_client = client
        self._max_concurrency = max_concurrency

    async def _fetch_single_date(
        self,
        client: httpx.AsyncClient,
        route: RouteConfig,
        travel_date: date,
        airlines: list[str],
    ) -> list[FlightQuote]:
        params: dict[str, Any] = {
            "engine": "google_flights",
            "departure_id": route.origin_iata,
            "arrival_id": route.destination_iata,
            "outbound_date": travel_date.isoformat(),
            "type": "2",  # One-way
            "stops": "1",  # Nonstop only
            "currency": route.currency,
            "hl": "en",
            "api_key": self.settings.serpapi_api_key,
        }
        if airlines:
            params["include_airlines"] = ",".join(airlines)

        response = await client.get(SERPAPI_ENDPOINT, params=params)
        if response.status_code != 200:
            raise ProviderError(
                f"SerpApi HTTP {response.status_code} for {route.origin_iata}->{route.destination_iata} "
                f"on {travel_date}: {response.text[:250]}"
            )
        payload = response.json()
        if "error" in payload:
            # Google Flights returns an error field when no flights exist on a given day
            err_msg = str(payload["error"])
            if "no results" in err_msg.lower() or "hasn't returned any results" in err_msg.lower():
                return []
            raise ProviderError(f"SerpApi error: {err_msg}")

        return parse_serpapi_response(
            payload=payload,
            currency=route.currency,
            allowed_airlines=airlines or None,
        )

    async def fetch_quotes(self, route: RouteConfig) -> list[FlightQuote]:
        """Fetch quotes for every date in the route's configured window."""
        if not self.settings.serpapi_api_key:
            raise ProviderError(
                "SERPAPI_API_KEY is not configured. Set it in .env or Modal Secrets."
            )

        airlines = resolve_airline_codes(route.airline, self.settings.airline_codes)
        today = utc_now().date()
        dates = [d for d in _iter_dates(route.date_from, route.date_to) if d >= today]
        if not dates:
            return []

        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def _bounded(client: httpx.AsyncClient, d: date) -> list[FlightQuote]:
            async with semaphore:
                return await self._fetch_single_date(client, route, d, airlines)

        if self._external_client is not None:
            results = await asyncio.gather(*(_bounded(self._external_client, d) for d in dates))
        else:
            async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
                results = await asyncio.gather(*(_bounded(client, d) for d in dates))

        quotes: list[FlightQuote] = []
        for batch in results:
            quotes.extend(batch)
        return quotes
