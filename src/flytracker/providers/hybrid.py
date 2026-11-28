"""Hybrid provider: routine Official API tracking + targeted Wizz Air direct deep checks."""

from __future__ import annotations

import logging
from datetime import date
from typing import TYPE_CHECKING

from flytracker.config import ProviderMode, Settings
from flytracker.models.domain import FlightQuote, RouteConfig
from flytracker.providers.base import FlightDataProvider, ProviderError

if TYPE_CHECKING:
    from flytracker.db.repository import FlightRepository

logger = logging.getLogger(__name__)


class HybridProvider:
    """Runs fast Official API queries routinely, triggering wizz_direct only on price dips.

    When an API quote drops near `route.target_max_price` or the route's historical minimum,
    HybridProvider queries `WizzAirDirectProvider` specifically for those dates to capture
    Wizz Discount Club (`wdc_price`) and `remaining_seats`.
    """

    name = ProviderMode.HYBRID.value

    def __init__(
        self,
        primary_provider: FlightDataProvider,
        deep_provider: FlightDataProvider,
        settings: Settings,
        repository: FlightRepository | None = None,
    ) -> None:
        self.primary_provider = primary_provider
        self.deep_provider = deep_provider
        self.settings = settings
        self.repository = repository

    def _select_deep_check_dates(
        self,
        route: RouteConfig,
        api_quotes: list[FlightQuote],
    ) -> list[date]:
        if not api_quotes:
            return []

        threshold = route.target_max_price
        if threshold is None and self.repository is not None:
            threshold = self.repository.get_route_historical_min(
                origin_iata=route.origin_iata,
                destination_iata=route.destination_iata,
                currency=route.currency,
            )

        if threshold is None:
            return []

        trigger_price = threshold * self.settings.hybrid_deep_check_threshold_ratio
        qualifying_dates = sorted(
            {
                q.departure_dt.date()
                for q in api_quotes
                if q.regular_price <= trigger_price
            }
        )
        return qualifying_dates

    async def fetch_quotes(self, route: RouteConfig) -> list[FlightQuote]:
        api_quotes = await self.primary_provider.fetch_quotes(route)
        deep_dates = self._select_deep_check_dates(route, api_quotes)

        if not deep_dates:
            return api_quotes

        deep_quotes: list[FlightQuote] = []
        for target_date in deep_dates:
            sub_route = route.model_copy(
                update={"date_from": target_date, "date_to": target_date}
            )
            try:
                batch = await self.deep_provider.fetch_quotes(sub_route)
                deep_quotes.extend(batch)
            except ProviderError as exc:
                logger.warning(
                    "Hybrid deep check via %s failed for %s->%s on %s (keeping API quotes): %s",
                    self.deep_provider.name,
                    route.origin_iata,
                    route.destination_iata,
                    target_date,
                    exc,
                )

        return api_quotes + deep_quotes

