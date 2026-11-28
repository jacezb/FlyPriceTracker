"""Base protocol and factory for configurable flight price providers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from flytracker.config import ProviderMode, Settings
from flytracker.models.domain import FlightQuote, RouteConfig

if TYPE_CHECKING:
    from flytracker.db.repository import FlightRepository

WIZZ_CARRIER_CODES = ("W6", "W4", "W9")
DIRECT_SCRAPING_MODES = frozenset(
    {ProviderMode.WIZZ_DIRECT, ProviderMode.WIZZ_LLM_MCP, ProviderMode.HYBRID}
)


class ProviderError(RuntimeError):
    """Raised when a flight price provider fails to retrieve data."""


@runtime_checkable
class FlightDataProvider(Protocol):
    """Pluggable interface for airline scrapers and official flight APIs."""

    name: str

    async def fetch_quotes(self, route: RouteConfig) -> list[FlightQuote]:
        """Fetch normalized flight quotes for the given route and date window."""
        ...


def resolve_airline_codes(route_airline: str, default_codes: list[str]) -> list[str]:
    """Expand logical carrier names like 'WIZZ' into operating IATA codes."""
    code = route_airline.strip().upper()
    if code in ("WIZZ", "WIZZAIR", "WIZZ_AIR"):
        return list(WIZZ_CARRIER_CODES)
    if code in ("ALL", "*"):
        return []
    if "," in code:
        return [c.strip().upper() for c in code.split(",") if c.strip()]
    return [code] if code else list(default_codes)


def create_provider(
    mode: ProviderMode,
    settings: Settings,
    repository: FlightRepository | None = None,
) -> FlightDataProvider:
    """Instantiate the configured provider implementation."""
    if mode in DIRECT_SCRAPING_MODES and not settings.enable_direct_scraping:
        raise ProviderError(
            f"Provider '{mode.value}' is disabled because ENABLE_DIRECT_SCRAPING=false. "
            "Set ENABLE_DIRECT_SCRAPING=true in .env to allow direct scraping, or use an API provider."
        )

    from flytracker.providers.fast_flights_provider import FastFlightsProvider
    from flytracker.providers.hybrid import HybridProvider
    from flytracker.providers.kiwi_tequila import KiwiTequilaProvider
    from flytracker.providers.serpapi_flights import SerpApiGoogleFlightsProvider
    from flytracker.providers.travelpayouts import TravelpayoutsProvider
    from flytracker.providers.wizzair_direct import WizzAirDirectProvider
    from flytracker.providers.wizzair_mcp_llm import WizzAirMcpLlmProvider

    if mode == ProviderMode.TRAVELPAYOUTS:
        return TravelpayoutsProvider(settings=settings)
    if mode == ProviderMode.FAST_FLIGHTS:
        return FastFlightsProvider(settings=settings)
    if mode == ProviderMode.SERPAPI:
        return SerpApiGoogleFlightsProvider(settings=settings)
    if mode == ProviderMode.KIWI:
        return KiwiTequilaProvider(settings=settings)
    if mode == ProviderMode.WIZZ_DIRECT:
        return WizzAirDirectProvider(settings=settings)
    if mode == ProviderMode.WIZZ_LLM_MCP:
        return WizzAirMcpLlmProvider(settings=settings)
    if mode == ProviderMode.HYBRID:
        primary: FlightDataProvider
        if settings.travelpayouts_api_token:
            primary = TravelpayoutsProvider(settings=settings)
        elif settings.serpapi_api_key:
            primary = SerpApiGoogleFlightsProvider(settings=settings)
        elif settings.kiwi_api_key:
            primary = KiwiTequilaProvider(settings=settings)
        else:
            primary = FastFlightsProvider(settings=settings)
        deep = WizzAirDirectProvider(settings=settings)
        return HybridProvider(
            primary_provider=primary,
            deep_provider=deep,
            settings=settings,
            repository=repository,
        )
    raise ProviderError(f"Unsupported provider mode: {mode}")

