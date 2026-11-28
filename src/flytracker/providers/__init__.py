"""Pluggable flight data acquisition providers (Official APIs + Direct Wizz Air)."""

from flytracker.providers.base import FlightDataProvider, ProviderError, create_provider
from flytracker.providers.fast_flights_provider import FastFlightsProvider
from flytracker.providers.hybrid import HybridProvider
from flytracker.providers.kiwi_tequila import KiwiTequilaProvider
from flytracker.providers.serpapi_flights import SerpApiGoogleFlightsProvider
from flytracker.providers.travelpayouts import TravelpayoutsProvider
from flytracker.providers.wizzair_direct import WizzAirDirectProvider
from flytracker.providers.wizzair_mcp_llm import McpRunController, WizzAirMcpLlmProvider

__all__ = [
    "FastFlightsProvider",
    "FlightDataProvider",
    "HybridProvider",
    "KiwiTequilaProvider",
    "McpRunController",
    "ProviderError",
    "SerpApiGoogleFlightsProvider",
    "TravelpayoutsProvider",
    "WizzAirDirectProvider",
    "WizzAirMcpLlmProvider",
    "create_provider",
]

