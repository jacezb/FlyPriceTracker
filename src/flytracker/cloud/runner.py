"""Core collection, inference, and alerting cycle shared by local CLI and Modal cloud."""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Callable

from flytracker.alerts.notifier import AlertNotifier
from flytracker.cloud.scheduler import compute_next_scrape_at
from flytracker.config import ProviderMode, Settings
from flytracker.db.analytics import FlightAnalytics
from flytracker.db.repository import FlightRepository
from flytracker.ml.predictor import PricePredictor
from flytracker.ml.round_trip import evaluate_round_trip_options
from flytracker.models.domain import RouteConfig, ScrapeRunSummary, SignalAction, utc_now
from flytracker.providers.base import ProviderError, create_provider

logger = logging.getLogger(__name__)

MAX_ROUND_TRIP_ALERTS_PER_ROUTE = 3


async def run_collection_cycle(
    repository: FlightRepository,
    settings: Settings,
    force_all: bool = False,
    provider_override: ProviderMode | None = None,
    send_alerts: bool = True,
    inter_route_jitter_seconds: tuple[float, float] = (2.0, 6.0),
    progress_callback: Callable[[str, float | None], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> ScrapeRunSummary:
    """Execute one complete scrape -> store -> predict -> alert cycle."""
    summary = ScrapeRunSummary()
    routes = (
        repository.list_routes(active_only=True)
        if force_all
        else repository.get_due_routes()
    )
    if not routes:
        return summary

    total_legs = sum(len(r.scrape_legs()) for r in routes)
    completed_legs = 0

    one_way_flight_ids: set[int] = set()
    scraped_round_trip_routes: list[RouteConfig] = []
    now = utc_now()

    cancelled = False
    for idx, route in enumerate(routes):
        if cancel_check and cancel_check():
            cancelled = True
            break
        if idx > 0 and inter_route_jitter_seconds[1] > 0:
            await asyncio.sleep(random.uniform(*inter_route_jitter_seconds))

        mode = provider_override or route.provider_override or settings.default_provider
        provider = create_provider(mode=mode, settings=settings, repository=repository)
        summary.routes_checked += 1
        summary.provider_usage[mode.value] = summary.provider_usage.get(mode.value, 0) + 1

        legs = route.scrape_legs()
        route_succeeded = False
        route_inserted = 0

        for leg_idx, leg in enumerate(legs):
            if cancel_check and cancel_check():
                cancelled = True
                break
            if progress_callback:
                progress_callback(
                    f"Checking route {idx + 1}/{len(routes)}: {leg.origin_iata} -> {leg.destination_iata}",
                    completed_legs / max(1, total_legs),
                )
            if leg_idx > 0 and inter_route_jitter_seconds[1] > 0:
                await asyncio.sleep(
                    random.uniform(
                        inter_route_jitter_seconds[0] * 0.5,
                        inter_route_jitter_seconds[1] * 0.5,
                    )
                )
            try:
                quotes = await provider.fetch_quotes(leg)
                summary.quotes_collected += len(quotes)
                inserted, flight_ids = repository.insert_quotes(quotes)
                summary.snapshots_inserted += inserted
                route_inserted += inserted
                route_succeeded = True
                if not route.is_round_trip:
                    one_way_flight_ids.update(flight_ids)
            except ProviderError as exc:
                msg = f"[{mode.value}] {leg.origin_iata}->{leg.destination_iata}: {exc}"
                logger.error(msg)
                summary.errors.append(msg)
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                msg = (
                    f"[{mode.value}] Unexpected error for "
                    f"{leg.origin_iata}->{leg.destination_iata}: {exc}"
                )
                logger.exception(msg)
                summary.errors.append(msg)
            finally:
                completed_legs += 1

        if route_succeeded and route.id is not None:
            next_ts = compute_next_scrape_at(route, now=now)
            repository.mark_route_scraped(route.id, scraped_at=now, next_scrape_at=next_ts)

        if route.is_round_trip and route_inserted > 0:
            scraped_round_trip_routes.append(route)

        if cancelled:
            break

    if progress_callback and not cancelled:
        progress_callback("Finalizing collection cycle...", 1.0)

    if send_alerts and (one_way_flight_ids or scraped_round_trip_routes):
        analytics = FlightAnalytics(repository.db_path)
        predictor = PricePredictor(settings.models_dir)
        notifier = AlertNotifier(settings)

        if one_way_flight_ids:
            one_way_routes = [r for r in routes if not r.is_round_trip]
            predictions = predictor.predict_flights(
                analytics=analytics,
                routes=one_way_routes,
                flight_ids=sorted(one_way_flight_ids),
            )
            for pred in predictions:
                if pred.action != SignalAction.BUY_NOW:
                    continue
                if repository.was_alert_sent_recently(
                    flight_id=pred.flight_id,
                    action=pred.action.value,
                    current_price=pred.current_price,
                    cooldown_hours=settings.alert_cooldown_hours,
                ):
                    continue
                delivered = notifier.send_prediction_alert(pred)
                if delivered:
                    repository.record_alert(
                        flight_id=pred.flight_id,
                        action=pred.action.value,
                        triggered_price=pred.current_price,
                        currency=pred.currency,
                        reason=pred.reason,
                    )
                    summary.alerts_sent += 1

        for rt_route in scraped_round_trip_routes:
            options = evaluate_round_trip_options(
                analytics=analytics,
                predictor=predictor,
                route=rt_route,
                default_airline_codes=settings.airline_codes,
                top_n=10,
            )
            sent_for_route = 0
            for opt in options:
                if sent_for_route >= MAX_ROUND_TRIP_ALERTS_PER_ROUTE:
                    break
                if opt.action != SignalAction.BUY_NOW:
                    continue
                if repository.was_round_trip_alert_sent_recently(
                    outbound_flight_id=opt.outbound_flight_id,
                    return_flight_id=opt.return_flight_id,
                    action=opt.action.value,
                    current_total_price=opt.total_price,
                    cooldown_hours=settings.alert_cooldown_hours,
                ):
                    continue
                delivered = notifier.send_round_trip_alert(opt)
                if delivered:
                    repository.record_round_trip_alert(
                        outbound_flight_id=opt.outbound_flight_id,
                        return_flight_id=opt.return_flight_id,
                        action=opt.action.value,
                        triggered_price=opt.total_price,
                        currency=opt.currency,
                        reason=opt.reason,
                        route_id=rt_route.id,
                    )
                    summary.alerts_sent += 1
                    sent_for_route += 1

    return summary

