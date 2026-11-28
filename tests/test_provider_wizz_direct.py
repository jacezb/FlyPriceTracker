"""Unit tests for Wizz Air direct payload parsers and HybridProvider orchestration."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from flytracker.config import ProviderMode, Settings
from flytracker.models.domain import FlightQuote, RouteConfig, utc_now
from flytracker.providers.base import ProviderError, create_provider
from flytracker.providers.hybrid import HybridProvider
from flytracker.providers.wizzair_direct import (
    extract_api_version,
    parse_wizz_search_response,
    parse_wizz_timetable_response,
)

SAMPLE_WIZZ_SEARCH_PAYLOAD = {
    "outboundFlights": [
        {
            "carrierCode": "W6",
            "flightNumber": "1301",
            "departureStation": "WAW",
            "arrivalStation": "LTN",
            "departureDateTime": "2026-12-20T06:25:00",
            "arrivalDateTime": "2026-12-20T08:15:00",
            "hasPromo": True,
            "fares": [
                {
                    "bundle": "BASIC",
                    "wdc": False,
                    "availableCount": 2,
                    "basePrice": {"amount": 169.0, "currencyCode": "PLN"},
                },
                {
                    "bundle": "WDC",
                    "wdc": True,
                    "availableCount": 2,
                    "basePrice": {"amount": 124.0, "currencyCode": "PLN"},
                },
            ],
        }
    ]
}

SAMPLE_WIZZ_TIMETABLE_PAYLOAD = {
    "outboundFlights": [
        {
            "departureDate": "2026-12-21T00:00:00",
            "priceType": "regular",
            "price": {"amount": 139.0, "currencyCode": "PLN"},
        }
    ]
}


def test_extract_api_version() -> None:
    assert extract_api_version("https://be.wizzair.com/29.27.0/Api/asset/locationInfo", strict_be_url=True) == "29.27.0"
    assert extract_api_version("https://cdn.example.com/lib/1.1.0/app.js", strict_be_url=True) is None
    assert extract_api_version("https://be.wizzair.com/25.4.1/Api") == "25.4.1"
    assert extract_api_version("build 24.11.0 deployed") == "24.11.0"
    assert extract_api_version("no version here") is None


def test_parse_wizz_search_extracts_wdc_and_seats() -> None:
    quotes = parse_wizz_search_response(SAMPLE_WIZZ_SEARCH_PAYLOAD)
    assert len(quotes) == 1
    q = quotes[0]
    assert q.flight_number == "W61301"
    assert q.regular_price == 169.0
    assert q.wdc_price == 124.0
    assert q.remaining_seats == 2
    assert q.is_promo_active is True
    assert q.source_provider == ProviderMode.WIZZ_DIRECT.value


def test_parse_wizz_timetable_response() -> None:
    quotes = parse_wizz_timetable_response(
        SAMPLE_WIZZ_TIMETABLE_PAYLOAD, origin_iata="WAW", destination_iata="LTN"
    )
    assert len(quotes) == 1
    assert quotes[0].regular_price == 139.0
    assert quotes[0].fare_class == "TIMETABLE"


class _StubProvider:
    def __init__(self, name: str, quotes: list[FlightQuote] | None = None, fail: bool = False):
        self.name = name
        self._quotes = quotes or []
        self._fail = fail
        self.calls: list[RouteConfig] = []

    async def fetch_quotes(self, route: RouteConfig) -> list[FlightQuote]:
        self.calls.append(route)
        if self._fail:
            raise ProviderError("Simulated block")
        return list(self._quotes)


async def test_hybrid_triggers_deep_check_only_on_price_dip() -> None:
    now = utc_now()
    dep = datetime.combine((now + timedelta(days=15)).date(), datetime.min.time(), tzinfo=UTC) + timedelta(hours=8)
    api_quote = FlightQuote(
        airline="W6",
        flight_number="W61301",
        origin_iata="WAW",
        destination_iata="LTN",
        departure_dt=dep,
        arrival_dt=dep + timedelta(hours=2),
        regular_price=150.0,
        currency="PLN",
        source_provider="serpapi",
    )
    deep_quote = api_quote.model_copy(
        update={"wdc_price": 105.0, "remaining_seats": 2, "source_provider": "wizz_direct"}
    )
    route = RouteConfig(
        origin_iata="WAW",
        destination_iata="LTN",
        date_from=dep.date(),
        date_to=dep.date(),
        target_max_price=160.0,
    )
    primary = _StubProvider("serpapi", [api_quote])
    deep = _StubProvider("wizz_direct", [deep_quote])

    hybrid = HybridProvider(primary, deep, Settings())
    quotes = await hybrid.fetch_quotes(route)
    assert len(quotes) == 2
    assert len(deep.calls) == 1
    assert any(q.wdc_price == 105.0 and q.remaining_seats == 2 for q in quotes)


async def test_hybrid_gracefully_keeps_api_quotes_if_direct_fails() -> None:
    now = utc_now()
    dep = datetime.combine((now + timedelta(days=15)).date(), datetime.min.time(), tzinfo=UTC) + timedelta(hours=8)
    api_quote = FlightQuote(
        airline="W6",
        flight_number="W61301",
        origin_iata="WAW",
        destination_iata="LTN",
        departure_dt=dep,
        arrival_dt=dep + timedelta(hours=2),
        regular_price=140.0,
        currency="PLN",
        source_provider="serpapi",
    )
    route = RouteConfig(
        origin_iata="WAW",
        destination_iata="LTN",
        date_from=dep.date(),
        date_to=dep.date(),
        target_max_price=160.0,
    )
    primary = _StubProvider("serpapi", [api_quote])
    deep = _StubProvider("wizz_direct", fail=True)

    hybrid = HybridProvider(primary, deep, Settings())
    quotes = await hybrid.fetch_quotes(route)
    assert len(quotes) == 1
    assert quotes[0].source_provider == "serpapi"


def test_direct_scraping_providers_blocked_when_feature_disabled() -> None:
    settings = Settings(enable_direct_scraping=False)
    assert ProviderMode.WIZZ_DIRECT not in settings.available_providers
    assert ProviderMode.HYBRID not in settings.available_providers
    assert ProviderMode.TRAVELPAYOUTS in settings.available_providers

    with pytest.raises(ProviderError, match="ENABLE_DIRECT_SCRAPING=false"):
        create_provider(ProviderMode.WIZZ_DIRECT, settings)

    with pytest.raises(ProviderError, match="ENABLE_DIRECT_SCRAPING=false"):
        create_provider(ProviderMode.HYBRID, settings)

