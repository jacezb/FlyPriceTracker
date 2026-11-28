"""Unit tests for Official Flight API providers (SerpApi Google Flights & Kiwi Tequila)."""

from __future__ import annotations

from datetime import date, timedelta

import httpx
import pytest
import respx

from flytracker.config import ProviderMode, Settings
from flytracker.models.domain import RouteConfig, utc_now
from flytracker.providers.base import ProviderError
from flytracker.providers.kiwi_tequila import (
    KIWI_SEARCH_ENDPOINT,
    KiwiTequilaProvider,
    parse_kiwi_response,
)
from flytracker.providers.serpapi_flights import (
    SERPAPI_ENDPOINT,
    SerpApiGoogleFlightsProvider,
    parse_serpapi_response,
)
from flytracker.providers.travelpayouts import (
    TRAVELPAYOUTS_ENDPOINT,
    TravelpayoutsProvider,
    parse_travelpayouts_response,
)

SAMPLE_SERPAPI_PAYLOAD = {
    "best_flights": [
        {
            "price": 179,
            "flights": [
                {
                    "departure_airport": {"id": "WAW", "time": "2026-12-20 06:25"},
                    "arrival_airport": {"id": "LTN", "time": "2026-12-20 08:15"},
                    "flight_number": "W6 1301",
                    "travel_class": "Economy",
                }
            ],
        },
        {
            # Multi-leg connecting flight should be filtered out
            "price": 450,
            "flights": [
                {"flight_number": "LO 281"},
                {"flight_number": "BA 450"},
            ],
        },
    ],
    "other_flights": [
        {
            "price": 215,
            "flights": [
                {
                    "departure_airport": {"id": "WAW", "time": "2026-12-20 19:10"},
                    "arrival_airport": {"id": "LTN", "time": "2026-12-20 21:00"},
                    "flight_number": "W4 5512",
                    "travel_class": "Economy",
                }
            ],
        },
        {
            # Non-Wizz carrier filtered out when allowed_airlines=["W6", "W4", "W9"]
            "price": 320,
            "flights": [
                {
                    "departure_airport": {"id": "WAW", "time": "2026-12-20 12:00"},
                    "arrival_airport": {"id": "LTN", "time": "2026-12-20 13:50"},
                    "flight_number": "FR 2201",
                    "travel_class": "Economy",
                }
            ],
        },
    ],
}

SAMPLE_KIWI_PAYLOAD = {
    "currency": "PLN",
    "data": [
        {
            "price": 149.5,
            "flyFrom": "WAW",
            "flyTo": "LTN",
            "availability": {"seats": 4},
            "route": [
                {
                    "airline": "W6",
                    "flight_no": 1303,
                    "flyFrom": "WAW",
                    "flyTo": "LTN",
                    "utc_departure": "2026-12-22T06:15:00.000Z",
                    "utc_arrival": "2026-12-22T08:55:00.000Z",
                    "fare_category": "M",
                }
            ],
        }
    ],
}


def test_parse_serpapi_filters_wizz_direct_flights() -> None:
    quotes = parse_serpapi_response(
        payload=SAMPLE_SERPAPI_PAYLOAD,
        currency="PLN",
        allowed_airlines=["W6", "W4", "W9"],
    )
    assert len(quotes) == 2
    assert {q.flight_number for q in quotes} == {"W61301", "W45512"}
    assert quotes[0].regular_price == 179.0
    assert quotes[0].source_provider == ProviderMode.SERPAPI.value
    assert quotes[0].origin_iata == "WAW"
    assert quotes[0].destination_iata == "LTN"


def test_parse_kiwi_response_extracts_seats_and_flight() -> None:
    quotes = parse_kiwi_response(
        payload=SAMPLE_KIWI_PAYLOAD,
        currency="PLN",
        allowed_airlines=["W6", "W4", "W9"],
    )
    assert len(quotes) == 1
    q = quotes[0]
    assert q.flight_number == "W61303"
    assert q.regular_price == 149.5
    assert q.remaining_seats == 4
    assert q.source_provider == ProviderMode.KIWI.value


@respx.mock
async def test_serpapi_provider_http_fetch() -> None:
    future_day = utc_now().date() + timedelta(days=10)
    settings = Settings(serpapi_api_key="test-key")
    route = RouteConfig(
        airline="WIZZ",
        origin_iata="WAW",
        destination_iata="LTN",
        date_from=future_day,
        date_to=future_day,
        currency="PLN",
    )
    respx.get(SERPAPI_ENDPOINT).mock(
        return_value=httpx.Response(200, json=SAMPLE_SERPAPI_PAYLOAD)
    )
    async with httpx.AsyncClient() as client:
        provider = SerpApiGoogleFlightsProvider(settings=settings, client=client)
        quotes = await provider.fetch_quotes(route)

    assert len(quotes) == 2
    assert quotes[0].currency == "PLN"


@respx.mock
async def test_kiwi_provider_http_fetch() -> None:
    future_day = utc_now().date() + timedelta(days=10)
    settings = Settings(kiwi_api_key="test-kiwi-key")
    route = RouteConfig(
        airline="WIZZ",
        origin_iata="WAW",
        destination_iata="LTN",
        date_from=future_day,
        date_to=future_day + timedelta(days=3),
        currency="PLN",
    )
    respx.get(KIWI_SEARCH_ENDPOINT).mock(
        return_value=httpx.Response(200, json=SAMPLE_KIWI_PAYLOAD)
    )
    async with httpx.AsyncClient() as client:
        provider = KiwiTequilaProvider(settings=settings, client=client)
        quotes = await provider.fetch_quotes(route)

    assert len(quotes) == 1
    assert quotes[0].flight_number == "W61303"


async def test_serpapi_missing_key_raises_provider_error() -> None:
    settings = Settings(serpapi_api_key=None)
    route = RouteConfig(
        origin_iata="WAW",
        destination_iata="LTN",
        date_from=date.today() + timedelta(days=5),
        date_to=date.today() + timedelta(days=5),
    )
    provider = SerpApiGoogleFlightsProvider(settings=settings)
    with pytest.raises(ProviderError, match="SERPAPI_API_KEY"):
        await provider.fetch_quotes(route)


SAMPLE_TRAVELPAYOUTS_V3_PAYLOAD = {
    "success": True,
    "currency": "pln",
    "data": [
        {
            "origin": "WAW",
            "destination": "TFS",
            "origin_airport": "WAW",
            "destination_airport": "TFS",
            "price": 349,
            "airline": "W6",
            "flight_number": "1491",
            "departure_at": "2027-01-12T07:10:00+01:00",
            "transfers": 0,
            "duration_to": 355,
        },
        {
            # Outside date window (should be filtered out)
            "origin_airport": "WAW",
            "destination_airport": "TFS",
            "price": 299,
            "airline": "W6",
            "flight_number": "1491",
            "departure_at": "2027-01-05T07:10:00+01:00",
            "transfers": 0,
            "duration_to": 355,
        },
        {
            # Non-Wizz carrier (filtered out when airline=WIZZ)
            "origin_airport": "WAW",
            "destination_airport": "TFS",
            "price": 410,
            "airline": "FR",
            "flight_number": "4011",
            "departure_at": "2027-01-15T10:00:00+01:00",
            "transfers": 0,
            "duration_to": 350,
        },
    ],
}


def test_parse_travelpayouts_filters_dates_and_airlines() -> None:
    quotes = parse_travelpayouts_response(
        payload=SAMPLE_TRAVELPAYOUTS_V3_PAYLOAD,
        currency="PLN",
        date_from=date(2027, 1, 10),
        date_to=date(2027, 2, 27),
        allowed_airlines=["W6", "W4", "W9"],
    )
    assert len(quotes) == 1
    q = quotes[0]
    assert q.flight_number == "W61491"
    assert q.regular_price == 349.0
    assert q.currency == "PLN"
    assert q.source_provider == ProviderMode.TRAVELPAYOUTS.value


@respx.mock
async def test_travelpayouts_fetches_each_month_once() -> None:
    settings = Settings(travelpayouts_api_token="tp-test-token")
    route = RouteConfig(
        airline="WIZZ",
        origin_iata="WAW",
        destination_iata="TFS",
        date_from=date(2027, 1, 10),
        date_to=date(2027, 2, 27),
        currency="PLN",
    )
    route_mock = respx.get(TRAVELPAYOUTS_ENDPOINT).mock(
        return_value=httpx.Response(200, json=SAMPLE_TRAVELPAYOUTS_V3_PAYLOAD)
    )
    async with httpx.AsyncClient() as client:
        provider = TravelpayoutsProvider(settings=settings, client=client)
        quotes = await provider.fetch_quotes(route)

    # 49-day span across Jan & Feb -> only 2 API calls total, requesting full limit=1000!
    assert route_mock.call_count == 2
    assert route_mock.calls[0].request.url.params["limit"] == "1000"
    assert len(quotes) == 2


async def test_travelpayouts_missing_token_raises() -> None:
    settings = Settings(travelpayouts_api_token="")
    route = RouteConfig(
        origin_iata="WAW",
        destination_iata="TFS",
        date_from=date(2027, 1, 10),
        date_to=date(2027, 1, 20),
    )
    provider = TravelpayoutsProvider(settings=settings)
    with pytest.raises(ProviderError, match="TRAVELPAYOUTS_API_TOKEN"):
        await provider.fetch_quotes(route)

