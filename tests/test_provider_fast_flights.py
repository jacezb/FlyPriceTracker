"""Unit tests for fast-flights (v3.x) provider and parser."""

from __future__ import annotations

from datetime import timedelta

from fast_flights import FlightsNotFound
from fast_flights.model import (
    Airline,
    Airport,
    CarbonEmission,
    Flights,
    JsMetadata,
    SimpleDatetime,
    SingleFlight,
)
from fast_flights.parser import ResultList

from flytracker.config import ProviderMode, Settings
from flytracker.models.domain import RouteConfig, utc_now
from flytracker.providers.base import create_provider
from flytracker.providers.fast_flights_provider import (
    FastFlightsProvider,
    parse_fast_flights_results,
    parse_google_flights_js_safe,
)


def _sample_results() -> ResultList:
    res = ResultList(
        [
            Flights(
                type="W6",
                price=159,
                airlines=["Wizz Air"],
                flights=[
                    SingleFlight(
                        from_airport=Airport(name="Warsaw Chopin", code="WAW"),
                        to_airport=Airport(name="London Luton", code="LTN"),
                        departure=SimpleDatetime(date=(2026, 12, 20), time=(6, 25)),
                        arrival=SimpleDatetime(date=(2026, 12, 20), time=(8, 15)),
                        duration=170,
                        plane_type="Airbus A321neo",
                    )
                ],
                carbon=CarbonEmission(typical_on_route=120000, emission=110000),
            ),
            Flights(
                type="FR",
                price=199,
                airlines=["Ryanair"],
                flights=[
                    SingleFlight(
                        from_airport=Airport(name="Warsaw Modlin", code="WMI"),
                        to_airport=Airport(name="London Stansted", code="STN"),
                        departure=SimpleDatetime(date=(2026, 12, 20), time=(10, 0)),
                        arrival=SimpleDatetime(date=(2026, 12, 20), time=(11, 50)),
                        duration=170,
                        plane_type="Boeing 737",
                    )
                ],
                carbon=CarbonEmission(typical_on_route=120000, emission=115000),
            ),
        ]
    )
    res.metadata = JsMetadata(
        alliances=[],
        airlines=[Airline(code="W6", name="Wizz Air"), Airline(code="FR", name="Ryanair")],
    )
    return res


def test_parse_fast_flights_filters_and_normalizes() -> None:
    quotes = parse_fast_flights_results(
        results=_sample_results(),
        currency="PLN",
        allowed_airlines=["W6", "W4", "W9"],
    )
    assert len(quotes) == 1
    q = quotes[0]
    assert q.airline == "W6"
    # WAW 06:25 CET (UTC+1 in Dec) normalizes to 05:25 UTC
    assert q.departure_dt.hour == 5 and q.departure_dt.minute == 25
    assert q.flight_number == "W6WAWLTN0525"
    assert q.regular_price == 159.0
    assert q.currency == "PLN"
    assert q.source_provider == ProviderMode.FAST_FLIGHTS.value


async def test_fast_flights_provider_fetch_and_not_found() -> None:
    future_day = utc_now().date() + timedelta(days=10)
    route = RouteConfig(
        airline="WIZZ",
        origin_iata="WAW",
        destination_iata="LTN",
        date_from=future_day,
        date_to=future_day + timedelta(days=1),
        currency="PLN",
    )

    calls = 0

    def _stub_fetcher(query, proxy=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            return _sample_results()
        raise FlightsNotFound("no flights on second day")

    provider = FastFlightsProvider(
        settings=Settings(),
        fetcher=_stub_fetcher,
        inter_date_delay_seconds=(0.0, 0.0),
    )
    quotes = await provider.fetch_quotes(route)
    assert calls == 2
    assert len(quotes) == 1
    assert quotes[0].regular_price == 159.0


def test_factory_creates_fast_flights_and_hybrid_defaults_to_fast_flights() -> None:
    settings = Settings(
        enable_direct_scraping=True,
        travelpayouts_api_token="",
        serpapi_api_key="",
        kiwi_api_key="",
        proxy_url="   ",
    )
    assert settings.travelpayouts_api_token is None
    assert settings.serpapi_api_key is None
    assert settings.kiwi_api_key is None
    assert settings.proxy_url is None

    p = create_provider(ProviderMode.FAST_FLIGHTS, settings)
    assert p.name == "fast_flights"

    hybrid = create_provider(ProviderMode.HYBRID, settings)
    assert hybrid.name == "hybrid"
    assert hybrid.primary_provider.name == "fast_flights"


def test_parse_google_flights_js_safe_handles_null_buckets_and_best_plus_other() -> None:
    import json

    # Empty day payload where payload[2] and payload[3] are both None (previously crashed upstream!)
    empty_payload = [[], [], None, None, None, None, [], [[], [[], []]]]
    empty_js = f"AF_initDataCallback({{key: 'ds:1', data:{json.dumps(empty_payload)}, sideChannel: {{}}}});"
    assert parse_google_flights_js_safe(empty_js) == []

    # Payload with a flight in payload[2][0] (Best), real flight number in leg[22], and missing extras
    leg = [None] * 23
    leg[3] = "WAW"
    leg[4] = "Warsaw Chopin"
    leg[5] = "Tenerife South"
    leg[6] = "TFS"
    leg[8] = [10, 50]
    leg[10] = [15, 55]
    leg[11] = 365
    leg[17] = "Airbus A321neo"
    leg[20] = [2027, 2, 15]
    leg[21] = [2027, 2, 15]
    leg[22] = ["W6", "1495", None, "Wizz Air"]

    flight_entry = [["W6", ["Wizz Air"], [leg]], [[None, 429]]]
    payload = [[], [], [[flight_entry]], None, None, None, [], [[], [[], [["W6", "Wizz Air"]]]]]
    js = f"AF_initDataCallback({{key: 'ds:1', data:{json.dumps(payload)}, sideChannel: {{}}}});"

    parsed = parse_google_flights_js_safe(js)
    assert len(parsed) == 1
    assert parsed[0].price == 429
    quotes = parse_fast_flights_results(parsed, currency="PLN", allowed_airlines=["W6", "W4", "W9"])
    assert len(quotes) == 1
    assert quotes[0].flight_number == "W61495"
    # WAW 10:50 CET -> 09:50 UTC; TFS 15:55 WET -> 15:55 UTC (matches Travelpayouts!)
    assert quotes[0].departure_dt.hour == 9 and quotes[0].departure_dt.minute == 50
    assert quotes[0].arrival_dt.hour == 15 and quotes[0].arrival_dt.minute == 55
    assert quotes[0].origin_iata == "WAW"
    assert quotes[0].destination_iata == "TFS"
    assert quotes[0].regular_price == 429.0


async def test_fast_flights_preserves_partial_results_on_mid_run_block() -> None:
    from flytracker.providers.base import ProviderError

    future_day = utc_now().date() + timedelta(days=10)
    route = RouteConfig(
        airline="WIZZ",
        origin_iata="WAW",
        destination_iata="LTN",
        date_from=future_day,
        date_to=future_day + timedelta(days=2),
        currency="PLN",
    )

    calls = 0

    def _stub_fetcher(query, proxy=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            return _sample_results()
        raise ProviderError("Google Flights blocked this IP with anti-bot CAPTCHA")

    provider = FastFlightsProvider(
        settings=Settings(),
        fetcher=_stub_fetcher,
        inter_date_delay_seconds=(0.0, 0.0),
        max_concurrency=1,
        max_retries=0,
    )
    quotes = await provider.fetch_quotes(route)
    assert len(quotes) == 1
    assert quotes[0].regular_price == 159.0
