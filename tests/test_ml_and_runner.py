"""Tests for DuckDB analytics, cold-start heuristics, LightGBM quantile training, and runner."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

from flytracker.cloud.runner import run_collection_cycle
from flytracker.config import ProviderMode, Settings
from flytracker.db.analytics import FlightAnalytics
from flytracker.db.repository import FlightRepository
from flytracker.ml.heuristics import evaluate_cold_start
from flytracker.ml.predictor import PricePredictor
from flytracker.models.domain import FlightQuote, RouteConfig, SignalAction


def _populate_synthetic_db(repo: FlightRepository, now: datetime) -> list[RouteConfig]:
    rng = random.Random(7)
    route = repo.add_or_update_route(
        RouteConfig(
            origin_iata="WAW",
            destination_iata="LTN",
            date_from=(now + timedelta(days=10)).date(),
            date_to=(now + timedelta(days=30)).date(),
            currency="PLN",
            target_max_price=150.0,
        )
    )
    quotes: list[FlightQuote] = []
    for day_offset in (12, 16, 22, 28):
        dep = datetime.combine(
            (now + timedelta(days=day_offset)).date(),
            datetime.min.time(),
            tzinfo=UTC,
        ) + timedelta(hours=7)
        for obs in range(20, 0, -1):
            scraped_at = now - timedelta(days=obs)
            days_left = (dep - scraped_at).total_seconds() / 86400.0
            price = round(180.0 + 30.0 * math.sin(obs * 0.5) + max(0.0, (14 - days_left) * 5.0) + rng.uniform(-5, 5), 2)
            quotes.append(
                FlightQuote(
                    airline="W6",
                    flight_number=f"W613{day_offset}",
                    origin_iata="WAW",
                    destination_iata="LTN",
                    departure_dt=dep,
                    arrival_dt=dep + timedelta(hours=2, minutes=30),
                    regular_price=price,
                    wdc_price=round(price - 40.0, 2) if obs % 4 == 0 else None,
                    currency="PLN",
                    remaining_seats=2 if obs == 1 and day_offset == 12 else 9,
                    source_provider="wizz_direct" if obs % 4 == 0 else "serpapi",
                    scraped_at=scraped_at,
                )
            )
    repo.insert_quotes(quotes)
    return [route]


def test_cold_start_heuristics_seat_scarcity_and_target() -> None:
    row = {
        "flight_id": 1,
        "flight_number": "W61301",
        "origin_iata": "WAW",
        "destination_iata": "LTN",
        "departure_dt": datetime(2026, 12, 20, 6, 30, tzinfo=UTC),
        "regular_price": 210.0,
        "wdc_price": 165.0,
        "currency": "PLN",
        "remaining_seats": 2,
        "hours_before_departure": 24.0 * 20,
        "route_p15_price": 140.0,
        "route_median_price": 200.0,
        "route_p75_price": 260.0,
        "route_price_zscore": 0.2,
        "route_obs_count": 10,
    }
    res_seats = evaluate_cold_start(row, target_max_price=None)
    assert res_seats.action == SignalAction.BUY_NOW
    assert "seat" in res_seats.reason.lower()

    row_high = dict(row, remaining_seats=None, regular_price=290.0, route_price_zscore=1.4, hours_before_departure=24.0 * 35)
    res_wait = evaluate_cold_start(row_high, target_max_price=160.0)
    assert res_wait.action == SignalAction.WAIT


def test_duckdb_analytics_and_lightgbm_quantile_training(tmp_path: Path) -> None:
    db_path = tmp_path / "ml.db"
    models_dir = tmp_path / "models"
    repo = FlightRepository(db_path)
    now = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
    routes = _populate_synthetic_db(repo, now)

    analytics = FlightAnalytics(db_path)
    curve = analytics.get_booking_curve("WAW", "LTN")
    assert not curve.empty

    comp = analytics.get_provider_comparison()
    assert set(comp["source_provider"]) == {"serpapi", "wizz_direct"}

    predictor = PricePredictor(models_dir)
    # Before training -> falls back cleanly to heuristic
    heuristic_preds = predictor.predict_flights(analytics=analytics, routes=routes)
    assert len(heuristic_preds) == 4
    assert all(p.model_source == "heuristic" for p in heuristic_preds)

    # Train LightGBM P10/P50/P90 models
    report = predictor.train(analytics)
    assert report["training_rows"] >= 40
    assert (models_dir / "lgbm_quantiles.joblib").exists()

    # After training -> uses LightGBM with non-crossing quantiles
    ml_preds = predictor.predict_flights(analytics=analytics, routes=routes)
    assert len(ml_preds) == 4
    assert all(p.model_source == "lightgbm" for p in ml_preds)
    for pred in ml_preds:
        assert pred.predicted_q10 is not None
        assert pred.predicted_q50 is not None
        assert pred.predicted_q90 is not None
        assert pred.predicted_q10 <= pred.predicted_q50 <= pred.predicted_q90


async def test_collection_runner_end_to_end(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "runner.db"
    repo = FlightRepository(db_path)
    settings = Settings(db_path=db_path, models_dir=tmp_path / "models", default_provider=ProviderMode.SERPAPI)
    now = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
    dep = now + timedelta(days=14)

    repo.add_or_update_route(
        RouteConfig(
            origin_iata="WAW",
            destination_iata="LTN",
            date_from=dep.date(),
            date_to=dep.date(),
            target_max_price=200.0,
        )
    )

    class _FakeProvider:
        name = "serpapi"

        async def fetch_quotes(self, route: RouteConfig) -> list[FlightQuote]:
            return [
                FlightQuote(
                    airline="W6",
                    flight_number="W61301",
                    origin_iata=route.origin_iata,
                    destination_iata=route.destination_iata,
                    departure_dt=dep,
                    arrival_dt=dep + timedelta(hours=2),
                    regular_price=145.0,
                    currency=route.currency,
                    source_provider="serpapi",
                )
            ]

    monkeypatch.setattr(
        "flytracker.cloud.runner.create_provider",
        lambda mode, settings, repository=None: _FakeProvider(),
    )

    summary = await run_collection_cycle(
        repository=repo,
        settings=settings,
        force_all=False,
        send_alerts=True,
        inter_route_jitter_seconds=(0.0, 0.0),
    )
    assert summary.routes_checked == 1
    assert summary.quotes_collected == 1
    assert summary.snapshots_inserted == 1
    assert summary.errors == []
    assert repo.get_stats()["snapshots"] == 1

