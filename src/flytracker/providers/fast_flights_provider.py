"""Free Google Flights Provider via `fast-flights` (v3.x Protobuf + primp, no API key)."""

from __future__ import annotations

import asyncio
import json
import logging
import random
from datetime import UTC, date, datetime, timedelta
from typing import Any

from fast_flights import FlightQuery, FlightsNotFound, Passengers, create_query, get_flights
from fast_flights.integrations.base import FetchIntegration
from fast_flights.model import (
    Airline,
    Airport,
    Alliance,
    CarbonEmission,
    Flights,
    JsMetadata,
    SimpleDatetime,
    SingleFlight,
)
from fast_flights.parser import ResultList
from fast_flights.querying import Query
from primp import Client as PrimpClient
from selectolax.lexbor import LexborHTMLParser

from flytracker.config import ProviderMode, Settings
from flytracker.models.domain import FlightQuote, RouteConfig, utc_now
from flytracker.providers.airports_tz import local_airport_dt_to_utc
from flytracker.providers.base import ProviderError, resolve_airline_codes

logger = logging.getLogger(__name__)

GOOGLE_FLIGHTS_SEARCH_URL = "https://www.google.com/travel/flights/search"
# Standard Google cookie-preference token (rejects tracking, skips EU consent interstitial)
_GOOGLE_SOCS_COOKIE = "CAESHAgBEhJnd3NfMjAyMzA4MTAtMF9SQzIaAmVuIAEaBgiAo_CmBg"


class ConsentAwareFetchIntegration(FetchIntegration):
    """Custom fast-flights fetcher with EU consent cookie & clear block diagnostics."""

    def __init__(self, proxy: str | None = None) -> None:
        self.proxy = proxy or None

    def fetch_html(self, q: Query | str, /) -> str:
        client = PrimpClient(
            impersonate="chrome_145",
            impersonate_os="macos",
            referer=True,
            proxy=self.proxy,
            cookie_store=True,
        )
        params = {**q.params(), "gl": "us"} if isinstance(q, Query) else {"q": q, "gl": "us"}
        headers = {
            "Cookie": f"SOCS={_GOOGLE_SOCS_COOKIE}",
            "Accept-Language": "en-US,en;q=0.9",
        }
        res = client.get(GOOGLE_FLIGHTS_SEARCH_URL, params=params, headers=headers)
        html = res.text
        final_url = str(getattr(res, "url", GOOGLE_FLIGHTS_SEARCH_URL))

        lower_html = html.lower()
        if "/sorry/" in final_url or "unusual traffic" in lower_html or "g-recaptcha" in lower_html:
            raise ProviderError(
                "Google Flights blocked this cloud IP with an anti-bot/CAPTCHA page. "
                "Use DEFAULT_PROVIDER=serpapi (250 free/mo) or configure PROXY_URL."
            )

        parser = LexborHTMLParser(html)
        if parser.css_first(r"script.ds\:1") is None:
            title_node = parser.css_first("title")
            title = title_node.text(strip=True) if title_node else "unknown"
            raise ProviderError(
                f"Google Flights page did not contain flight data (HTTP {res.status_code}, "
                f"url={final_url[:90]}, title={title!r})."
            )

        return html

def _parse_gf_time(value: Any) -> tuple[int, int]:
    """Expand Google Flights JS time pair (`[8]` -> 08:00, `[None, 31]` -> 00:31)."""
    padded = [*(value or []), None, None]
    return (int(padded[0] or 0), int(padded[1] or 0))


def parse_google_flights_js_safe(js: str) -> ResultList:
    """Null-safe parser for Google Flights `script.ds:1` payload.

    Fixes upstream `fast_flights.parser.parse_js` crashes when a date has no flights
    (`payload[3]` is `None`) or when optional metadata/price/carbon fields are `None`,
    and inspects both `Best flights` (`payload[2][0]`) and `Other flights` (`payload[3][0]`).
    """
    if "data:" not in js:
        return ResultList()
    data = js.split("data:", 1)[1].rsplit(",", 1)[0]
    if data.endswith("errorHasStatus: true"):
        return ResultList()

    payload = json.loads(data)
    flights = ResultList()
    alliances: list[Alliance] = []
    airlines: list[Airline] = []

    if (
        isinstance(payload, list)
        and len(payload) > 7
        and isinstance(payload[7], list)
        and len(payload[7]) > 1
        and isinstance(payload[7][1], list)
    ):
        meta_block = payload[7][1]
        if len(meta_block) > 0 and isinstance(meta_block[0], list):
            for entry in meta_block[0]:
                if isinstance(entry, list) and len(entry) >= 2 and entry[0] and entry[1]:
                    alliances.append(Alliance(code=str(entry[0]), name=str(entry[1])))
        if len(meta_block) > 1 and isinstance(meta_block[1], list):
            for entry in meta_block[1]:
                if isinstance(entry, list) and len(entry) >= 2 and entry[0] and entry[1]:
                    airlines.append(Airline(code=str(entry[0]), name=str(entry[1])))

    meta = JsMetadata(alliances=alliances, airlines=airlines)
    flights.metadata = meta
    flight_numbers: dict[tuple[str, str, tuple[int, int, int], tuple[int, int]], str] = {}

    if not isinstance(payload, list):
        flights.flight_numbers = flight_numbers  # type: ignore[attr-defined]
        return flights

    raw_groups: list[list[Any]] = []
    for bucket_idx in (2, 3):
        if (
            len(payload) > bucket_idx
            and isinstance(payload[bucket_idx], list)
            and len(payload[bucket_idx]) > 0
            and isinstance(payload[bucket_idx][0], list)
        ):
            raw_groups.append(payload[bucket_idx][0])

    seen_keys: set[tuple[Any, ...]] = set()
    for group in raw_groups:
        for item in group:
            if not isinstance(item, list) or len(item) < 2:
                continue
            flight = item[0]
            price_block = item[1]
            if (
                not isinstance(flight, list)
                or len(flight) < 3
                or not isinstance(price_block, list)
                or len(price_block) < 1
                or not isinstance(price_block[0], list)
                or len(price_block[0]) < 2
                or price_block[0][1] is None
            ):
                continue

            try:
                price = float(price_block[0][1])
            except (TypeError, ValueError):
                continue

            typ = flight[0] or ""
            item_airlines = flight[1] if isinstance(flight[1], list) else []
            raw_legs = flight[2] if isinstance(flight[2], list) else []
            sg_flights: list[SingleFlight] = []

            for single_flight in raw_legs:
                if not isinstance(single_flight, list) or len(single_flight) < 22:
                    continue
                if not single_flight[3] or not single_flight[6]:
                    continue
                if not isinstance(single_flight[20], list) or not isinstance(single_flight[21], list):
                    continue
                try:
                    from_airport = Airport(
                        code=str(single_flight[3]),
                        name=str(single_flight[4] or single_flight[3]),
                    )
                    to_airport = Airport(
                        code=str(single_flight[6]),
                        name=str(single_flight[5] or single_flight[6]),
                    )
                    dep_time = _parse_gf_time(single_flight[8])
                    dep_date = (
                        int(single_flight[20][0]),
                        int(single_flight[20][1]),
                        int(single_flight[20][2]),
                    )
                    arr_time = _parse_gf_time(single_flight[10])
                    arr_date = (
                        int(single_flight[21][0]),
                        int(single_flight[21][1]),
                        int(single_flight[21][2]),
                    )
                    duration = int(single_flight[11] or 0)
                    plane_type = str(single_flight[17] or "")
                    sg_flights.append(
                        SingleFlight(
                            from_airport=from_airport,
                            to_airport=to_airport,
                            departure=SimpleDatetime(date=dep_date, time=dep_time),
                            arrival=SimpleDatetime(date=arr_date, time=arr_time),
                            duration=duration,
                            plane_type=plane_type,
                        )
                    )
                    # Extract real flight number from single_flight[22] = ['W6', '1495', None, 'Wizz Air']
                    if (
                        len(single_flight) > 22
                        and isinstance(single_flight[22], list)
                        and len(single_flight[22]) >= 2
                        and single_flight[22][0]
                        and single_flight[22][1]
                    ):
                        raw_carrier = str(single_flight[22][0]).strip().upper()
                        raw_num = str(single_flight[22][1]).strip().upper().replace(" ", "")
                        full_num = raw_num if raw_num.startswith(raw_carrier) else f"{raw_carrier}{raw_num}"
                        flight_numbers[(from_airport.code.upper(), to_airport.code.upper(), dep_date, dep_time)] = full_num
                except (TypeError, ValueError, IndexError):
                    continue

            if not sg_flights:
                continue

            dedup_key = (
                str(typ),
                tuple(str(a) for a in item_airlines),
                sg_flights[0].from_airport.code,
                sg_flights[0].to_airport.code,
                sg_flights[0].departure.date,
                sg_flights[0].departure.time,
                price,
            )
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            extras = flight[22] if len(flight) > 22 and isinstance(flight[22], list) else []
            carbon_emission = extras[7] if len(extras) > 7 and extras[7] is not None else 0
            typical_carbon = extras[8] if len(extras) > 8 and extras[8] is not None else 0

            flights.append(
                Flights(
                    type=str(typ),
                    price=round(price),
                    airlines=[str(a) for a in item_airlines],
                    flights=sg_flights,
                    carbon=CarbonEmission(
                        typical_on_route=typical_carbon,
                        emission=carbon_emission,
                    ),
                )
            )

    flights.flight_numbers = flight_numbers  # type: ignore[attr-defined]
    return flights


def parse_google_flights_html_safe(html: str) -> ResultList:
    """Extract and safely parse `script.ds:1` from Google Flights HTML."""
    parser = LexborHTMLParser(html)
    script = parser.css_first(r"script.ds\:1")
    if script is None:
        return ResultList()
    return parse_google_flights_js_safe(script.text())


_AIRLINE_NAME_HINTS: dict[str, str] = {
    "WIZZ AIR": "W6",
    "WIZZ AIR HUNGARY": "W6",
    "WIZZ AIR MALTA": "W4",
    "WIZZ AIR UK": "W9",
    "WIZZ AIR ABU DHABI": "5W",
    "RYANAIR": "FR",
    "LOT": "LO",
}


def _iter_dates(date_from: date, date_to: date) -> list[date]:
    days = (date_to - date_from).days
    return [date_from + timedelta(days=offset) for offset in range(days + 1)]


def _simple_dt_to_utc(sdt: SimpleDatetime, airport_iata: str | None = None) -> datetime:
    year, month, day = sdt.date
    hour, minute = sdt.time
    if airport_iata:
        return local_airport_dt_to_utc((year, month, day), (hour, minute), airport_iata)
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def _resolve_carrier_code(item: Flights, metadata: JsMetadata | None) -> str:
    """Resolve 2-letter IATA airline code from fast-flights result & metadata."""
    raw_type = str(item.type or "").strip().upper()
    if len(raw_type) == 2 and raw_type.isalnum():
        return raw_type

    name_to_code: dict[str, str] = {}
    if metadata is not None:
        for airline in metadata.airlines:
            name_to_code[airline.name.strip().upper()] = airline.code.strip().upper()

    for raw_name in item.airlines or []:
        upper_name = str(raw_name).strip().upper()
        if len(upper_name) == 2 and upper_name.isalnum():
            return upper_name
        if upper_name in name_to_code:
            return name_to_code[upper_name]
        for hint_name, code in _AIRLINE_NAME_HINTS.items():
            if hint_name in upper_name:
                return code

    if item.airlines:
        return str(item.airlines[0]).strip().upper()[:2]
    return "XX"


def parse_fast_flights_results(
    results: list[Flights],
    currency: str,
    allowed_airlines: list[str] | None = None,
    metadata: JsMetadata | None = None,
    scraped_at: datetime | None = None,
) -> list[FlightQuote]:
    """Normalize `fast_flights.get_flights` results into FlightQuote objects."""
    timestamp = scraped_at or utc_now()
    quotes: list[FlightQuote] = []
    allowed = {c.upper() for c in allowed_airlines} if allowed_airlines else None
    meta = metadata or getattr(results, "metadata", None)
    flight_numbers_map: dict[tuple[str, str, tuple[int, int, int], tuple[int, int]], str] = (
        getattr(results, "flight_numbers", None) or {}
    )

    for item in results:
        if not item.price or item.price <= 0:
            continue
        legs = item.flights or []
        if len(legs) != 1:
            # Keep direct single-leg flights for clean airline price trajectories
            continue

        carrier = _resolve_carrier_code(item, meta)
        if allowed and carrier not in allowed:
            continue

        leg = legs[0]
        origin = str(leg.from_airport.code).strip().upper()
        dest = str(leg.to_airport.code).strip().upper()
        if len(origin) != 3 or len(dest) != 3:
            continue

        try:
            dep_dt = _simple_dt_to_utc(leg.departure, airport_iata=origin)
            arr_dt = _simple_dt_to_utc(leg.arrival, airport_iata=dest)
            fn_key = (
                origin,
                dest,
                (int(leg.departure.date[0]), int(leg.departure.date[1]), int(leg.departure.date[2])),
                (int(leg.departure.time[0]), int(leg.departure.time[1])),
            )
            # Prefer real carrier flight number (e.g. W61495) so records merge cleanly with Travelpayouts
            flight_number = flight_numbers_map.get(
                fn_key, f"{carrier}{origin}{dest}{dep_dt.strftime('%H%M')}"
            )

            quotes.append(
                FlightQuote(
                    airline=carrier,
                    flight_number=flight_number,
                    origin_iata=origin,
                    destination_iata=dest,
                    departure_dt=dep_dt,
                    arrival_dt=arr_dt,
                    regular_price=float(item.price),
                    wdc_price=None,
                    currency=currency.upper(),
                    remaining_seats=None,
                    fare_class="ECONOMY",
                    is_promo_active=False,
                    source_provider=ProviderMode.FAST_FLIGHTS.value,
                    scraped_at=timestamp,
                )
            )
        except (ValueError, TypeError) as exc:  # pragma: no cover - defensive parsing
            logger.debug("Skipping malformed fast-flights leg: %s", exc)

    return quotes


class FastFlightsProvider:
    """Zero-cost Google Flights provider powered by `fast-flights` (no API key needed)."""

    name = ProviderMode.FAST_FLIGHTS.value

    def __init__(
        self,
        settings: Settings,
        fetcher: Any | None = None,
        inter_date_delay_seconds: tuple[float, float] = (0.4, 1.0),
        max_concurrency: int = 2,
        max_retries: int = 1,
    ) -> None:
        self.settings = settings
        self._fetcher = fetcher or get_flights
        self._inter_date_delay = inter_date_delay_seconds
        self._max_concurrency = max_concurrency
        self._max_retries = max_retries

    def _fetch_single_date_sync(
        self,
        route: RouteConfig,
        travel_date: date,
        airlines: list[str],
    ) -> list[FlightQuote]:
        flight_query = FlightQuery(
            date=travel_date.isoformat(),
            from_airport=route.origin_iata,
            to_airport=route.destination_iata,
            max_stops=0,
            airlines=airlines or None,
        )
        query = create_query(
            flights=[flight_query],
            seat="economy",
            trip="one-way",
            passengers=Passengers(adults=1),
            language="en",
            currency=route.currency,
            max_stops=0,
        )
        proxy = self.settings.proxy_url or None
        try:
            if self._fetcher is get_flights:
                integration = ConsentAwareFetchIntegration(proxy=proxy)
                html = integration.fetch_html(query)
                results = parse_google_flights_html_safe(html)
            else:
                results = self._fetcher(query, proxy=proxy)
        except FlightsNotFound:
            return []
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(
                f"fast-flights error for {route.origin_iata}->{route.destination_iata} "
                f"on {travel_date}: {exc}"
            ) from exc

        return parse_fast_flights_results(
            results=results,
            currency=route.currency,
            allowed_airlines=airlines or None,
        )

    @staticmethod
    def _is_block_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(tok in msg for tok in ("anti-bot", "captcha", "blocked", "/sorry/", "unusual traffic"))

    async def fetch_quotes(self, route: RouteConfig) -> list[FlightQuote]:
        """Fetch quotes for every upcoming date in the route window with gentle pacing & partial save."""
        airlines = resolve_airline_codes(route.airline, self.settings.airline_codes)
        today = utc_now().date()
        dates = [d for d in _iter_dates(route.date_from, route.date_to) if d >= today]
        if not dates:
            return []

        async def _fetch_with_retry(travel_date: date) -> list[FlightQuote]:
            last_exc: Exception | None = None
            for attempt in range(self._max_retries + 1):
                try:
                    return await asyncio.to_thread(
                        self._fetch_single_date_sync,
                        route,
                        travel_date,
                        airlines,
                    )
                except Exception as exc:
                    last_exc = exc
                    if self._is_block_error(exc) or attempt >= self._max_retries:
                        raise
                    await asyncio.sleep(random.uniform(1.0, 2.0))
            assert last_exc is not None
            raise last_exc

        # Probe first date before fanning out so immediate IP blocks fail fast in 1 request
        first_batch = await _fetch_with_retry(dates[0])
        if len(dates) == 1:
            return first_batch

        semaphore = asyncio.Semaphore(self._max_concurrency)
        stop_event = asyncio.Event()
        skipped_due_to_block = 0

        async def _bounded(travel_date: date) -> list[FlightQuote]:
            nonlocal skipped_due_to_block
            if stop_event.is_set():
                skipped_due_to_block += 1
                return []
            async with semaphore:
                if stop_event.is_set():
                    skipped_due_to_block += 1
                    return []
                if self._inter_date_delay[1] > 0:
                    await asyncio.sleep(random.uniform(*self._inter_date_delay))
                if stop_event.is_set():
                    skipped_due_to_block += 1
                    return []
                return await _fetch_with_retry(travel_date)

        rest_results = await asyncio.gather(
            *(_bounded(d) for d in dates[1:]),
            return_exceptions=True,
        )
        quotes: list[FlightQuote] = list(first_batch)
        block_error: Exception | None = None
        other_errors: list[Exception] = []

        for travel_date, outcome in zip(dates[1:], rest_results, strict=True):
            if isinstance(outcome, Exception):
                if self._is_block_error(outcome):
                    stop_event.set()
                    if block_error is None:
                        block_error = outcome
                    logger.warning(
                        "fast-flights encountered anti-bot/block on %s->%s (%s); "
                        "preserving partial results collected so far.",
                        route.origin_iata,
                        route.destination_iata,
                        travel_date,
                    )
                else:
                    logger.warning(
                        "fast-flights skipped %s->%s on %s: %s",
                        route.origin_iata,
                        route.destination_iata,
                        travel_date,
                        outcome,
                    )
                    other_errors.append(outcome)
            else:
                quotes.extend(outcome)

        if block_error is not None and not quotes:
            raise ProviderError(str(block_error)) from block_error

        if block_error is not None and quotes:
            logger.warning(
                "fast-flights saved %d partial quote(s) for %s->%s before rate-limit/block "
                "(%d date(s) skipped).",
                len(quotes),
                route.origin_iata,
                route.destination_iata,
                skipped_due_to_block + 1,
            )
            return quotes

        if not quotes and len(other_errors) == len(dates) - 1 and not first_batch:
            raise ProviderError(str(other_errors[0]))
        return quotes
