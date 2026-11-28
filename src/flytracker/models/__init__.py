"""Domain models for routes, flight quotes, snapshots, and ML predictions."""

from flytracker.models.domain import (
    FlightQuote,
    PredictionResult,
    PriceSnapshot,
    RouteConfig,
    ScrapeRunSummary,
    SignalAction,
)

__all__ = [
    "FlightQuote",
    "PredictionResult",
    "PriceSnapshot",
    "RouteConfig",
    "ScrapeRunSummary",
    "SignalAction",
]

