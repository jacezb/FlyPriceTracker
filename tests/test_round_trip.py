"""Comprehensive tests for round-trip tracking, SQLite migration, DuckDB pairing, runner & CLI."""

from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from flytracker.alerts.notifier import AlertNotifier
from flytracker.cli import app as cli_app
from flytracker.cloud.runner import run_collection_cycle
from flytracker.config import ProviderMode, Settings, get_settings
from flytracker.db.analytics import FlightAnalytics
from flytracker.db.repository import FlightRepository
from flytracker.ml.predictor import PricePredictor
from flytracker.ml.round_trip import evaluate_round_trip_options
from flytracker.models.domain import FlightQuote, RouteConfig, SignalAction, TripType


def test_route_config_round_trip_validation_and_scrape_legs() -> None:
    rt = RouteConfig(
        airline="WIZZ",
        origin_iata="WAW",
        destination_iata="TFS",
        date_from=date(2027, 1, 10),
        date_to=date(2027, 2, 27),
        currency="PLN",
        target_max_price=650.0,
        trip_type=TripType.ROUND_TRIP,
        min_stay_days=7,
        max_stay_days=10,
    )
    assert rt.is_round_trip is True
    assert rt.route_label == "WAW <-> TFS"
    assert rt.stay_range_label == "7-10d"

    legs = rt.scrape_legs()
    assert len(legs) == 2
    out_leg, ret_leg = legs
    assert out_leg.origin_iata == "WAW"
    assert out_leg.destination_iata == "TFS"
    assert out_leg.date_from == date(2027, 1, 10)
    assert out_leg.date_to == date(2027, 2, 20)  # 2027-02-27 minus min_stay_days (7)
    assert out_leg.is_round_trip is False
    assert out_leg.target_max_price is None

    assert ret_leg.origin_iata == "TFS"
    assert ret_leg.destination_iata == "WAW"
    assert ret_leg.date_from == date(2027, 1, 17)  # 2027-01-10 plus min_stay_days (7)
    assert ret_leg.date_to == date(2027, 2, 27)
    assert ret_leg.is_round_trip is False
    assert ret_leg.target_max_price is None

    # Exact stay mirroring when only min_stay_days is provided
    exact_rt = RouteConfig(
        origin_iata="WAW",
        destination_iata="LTN",
        date_from=date(2027, 3, 1),
        date_to=date(2027, 3, 15),
        trip_type=TripType.ROUND_TRIP,
        min_stay_days=5,
    )
    assert exact_rt.max_stay_days == 5
    assert exact_rt.stay_range_label == "5d"

    # Invalid: period shorter than min_stay_days
    with pytest.raises(ValueError, match="shorter than min_stay_days"):
        RouteConfig(
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=date(2027, 1, 10),
            date_to=date(2027, 1, 14),
            trip_type=TripType.ROUND_TRIP,
            min_stay_days=7,
            max_stay_days=10,
        )

    # Invalid: max_stay_days < min_stay_days
    with pytest.raises(ValueError, match="max_stay_days"):
        RouteConfig(
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=date(2027, 1, 10),
            date_to=date(2027, 2, 10),
            trip_type=TripType.ROUND_TRIP,
            min_stay_days=10,
            max_stay_days=5,
        )

    # Invalid: stay days on one-way route
    with pytest.raises(ValueError, match="only valid when trip_type"):
        RouteConfig(
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=date(2027, 1, 10),
            date_to=date(2027, 2, 10),
            trip_type=TripType.ONE_WAY,
            min_stay_days=7,
        )


def test_sqlite_legacy_migration_and_round_trip_upsert(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    # Create an old-schema tracked_routes table without trip_type/min_stay_days/max_stay_days
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE tracked_routes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            airline TEXT NOT NULL DEFAULT 'WIZZ',
            origin_iata TEXT NOT NULL,
            destination_iata TEXT NOT NULL,
            date_from TEXT NOT NULL,
            date_to TEXT NOT NULL,
            currency TEXT NOT NULL DEFAULT 'PLN',
            provider_override TEXT,
            target_max_price REAL,
            is_active INTEGER NOT NULL DEFAULT 1,
            last_scraped_at TEXT,
            next_scrape_at TEXT,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            UNIQUE(airline, origin_iata, destination_iata, date_from, date_to)
        );
        INSERT INTO tracked_routes (
            airline, origin_iata, destination_iata, date_from, date_to, currency
        ) VALUES ('WIZZ', 'WAW', 'TFS', '2027-01-10', '2027-02-27', 'PLN');
        """
    )
    conn.commit()
    conn.close()

    repo = FlightRepository(db_path)
    routes = repo.list_routes()
    assert len(routes) == 1
    assert routes[0].trip_type == TripType.ONE_WAY
    assert routes[0].min_stay_days is None

    # Upgrade existing route in place to round-trip
    upgraded = repo.add_or_update_route(
        RouteConfig(
            airline="WIZZ",
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=date(2027, 1, 10),
            date_to=date(2027, 2, 27),
            currency="PLN",
            target_max_price=700.0,
            trip_type=TripType.ROUND_TRIP,
            min_stay_days=7,
            max_stay_days=10,
        )
    )
    assert upgraded.id == routes[0].id
    assert upgraded.is_round_trip is True
    assert upgraded.min_stay_days == 7
    assert upgraded.max_stay_days == 10
    assert upgraded.target_max_price == 700.0


def test_duckdb_round_trip_pairing_matrix_and_pair_history(tmp_path: Path) -> None:
    db_path = tmp_path / "rt_analytics.db"
    repo = FlightRepository(db_path)
    now = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)

    def _dt(day_str: str, hour: int) -> datetime:
        return datetime.fromisoformat(f"{day_str}T{hour:02d}:00:00+00:00")

    # Insert outbound (WAW -> TFS) and return (TFS -> WAW) across two scrape timestamps
    quotes = [
        # Outbound Jan 10 (W6): 300 -> 240 PLN
        FlightQuote(
            airline="W6",
            flight_number="W61491",
            origin_iata="WAW",
            destination_iata="TFS",
            departure_dt=_dt("2027-01-10", 10),
            arrival_dt=_dt("2027-01-10", 16),
            regular_price=300.0,
            wdc_price=255.0,
            currency="PLN",
            scraped_at=now - timedelta(days=2),
        ),
        FlightQuote(
            airline="W6",
            flight_number="W61491",
            origin_iata="WAW",
            destination_iata="TFS",
            departure_dt=_dt("2027-01-10", 10),
            arrival_dt=_dt("2027-01-10", 16),
            regular_price=240.0,
            wdc_price=195.0,
            currency="PLN",
            scraped_at=now - timedelta(days=1),
        ),
        # Outbound Jan 14 (W4): 190 PLN
        FlightQuote(
            airline="W4",
            flight_number="W41493",
            origin_iata="WAW",
            destination_iata="TFS",
            departure_dt=_dt("2027-01-14", 9),
            arrival_dt=_dt("2027-01-14", 15),
            regular_price=190.0,
            currency="PLN",
            scraped_at=now - timedelta(days=1),
        ),
        # Return Jan 15 (stay 5d from Jan 10 -> outside 7..10d; stay 1d from Jan 14 -> outside)
        FlightQuote(
            airline="W6",
            flight_number="W61492",
            origin_iata="TFS",
            destination_iata="WAW",
            departure_dt=_dt("2027-01-15", 17),
            arrival_dt=_dt("2027-01-15", 23),
            regular_price=110.0,
            currency="PLN",
            scraped_at=now - timedelta(days=1),
        ),
        # Return Jan 18 (stay 8d from Jan 10 -> VALID, total 240+210=450 PLN)
        FlightQuote(
            airline="W6",
            flight_number="W61494",
            origin_iata="TFS",
            destination_iata="WAW",
            departure_dt=_dt("2027-01-18", 17),
            arrival_dt=_dt("2027-01-18", 23),
            regular_price=260.0,
            wdc_price=215.0,
            currency="PLN",
            scraped_at=now - timedelta(days=2),
        ),
        FlightQuote(
            airline="W6",
            flight_number="W61494",
            origin_iata="TFS",
            destination_iata="WAW",
            departure_dt=_dt("2027-01-18", 17),
            arrival_dt=_dt("2027-01-18", 23),
            regular_price=210.0,
            wdc_price=165.0,
            currency="PLN",
            scraped_at=now - timedelta(days=1),
        ),
        # Return Jan 21 (stay 7d from Jan 14 -> VALID, mixed W4+W6, total 190+200=390 PLN CHEAPEST!)
        FlightQuote(
            airline="W6",
            flight_number="W61496",
            origin_iata="TFS",
            destination_iata="WAW",
            departure_dt=_dt("2027-01-21", 17),
            arrival_dt=_dt("2027-01-21", 23),
            regular_price=200.0,
            currency="PLN",
            scraped_at=now - timedelta(days=1),
        ),
        # Return Jan 22 in EUR -> MUST NOT be paired with PLN outbound!
        FlightQuote(
            airline="W6",
            flight_number="W61498",
            origin_iata="TFS",
            destination_iata="WAW",
            departure_dt=_dt("2027-01-22", 17),
            arrival_dt=_dt("2027-01-22", 23),
            regular_price=40.0,
            currency="EUR",
            scraped_at=now - timedelta(days=1),
        ),
        # Return Jan 28 (stay 14d from Jan 14 -> outside 7..10d)
        FlightQuote(
            airline="W6",
            flight_number="W61499",
            origin_iata="TFS",
            destination_iata="WAW",
            departure_dt=_dt("2027-01-28", 17),
            arrival_dt=_dt("2027-01-28", 23),
            regular_price=99.0,
            currency="PLN",
            scraped_at=now - timedelta(days=1),
        ),
    ]
    repo.insert_quotes(quotes)

    analytics = FlightAnalytics(db_path)
    corridors = analytics.get_bidirectional_corridors()
    assert not corridors.empty
    assert any(
        (corridors["origin_iata"] == "WAW")
        & (corridors["destination_iata"] == "TFS")
        & (corridors["currency"] == "PLN")
    )

    df = analytics.find_round_trip_options(
        origin_iata="WAW",
        destination_iata="TFS",
        date_from=date(2027, 1, 10),
        date_to=date(2027, 1, 31),
        min_stay_days=7,
        max_stay_days=10,
        currency="PLN",
        allowed_airlines=["W6", "W4", "W9"],
        upcoming_only=False,
    )
    # Valid pairs in 7..10d: (Jan 14 -> Jan 21, 7d, 390 PLN) and (Jan 10 -> Jan 18, 8d, 450 PLN)
    assert len(df) == 2
    assert df.iloc[0]["total_price"] == 390.0
    assert df.iloc[0]["stay_days"] == 7
    assert df.iloc[0]["outbound_airline"] == "W4"
    assert df.iloc[0]["return_airline"] == "W6"

    assert df.iloc[1]["total_price"] == 450.0
    assert df.iloc[1]["total_wdc_price"] == 360.0
    assert df.iloc[1]["stay_days"] == 8

    # Matrix check
    mat = analytics.get_round_trip_price_matrix(
        origin_iata="WAW",
        destination_iata="TFS",
        date_from=date(2027, 1, 10),
        date_to=date(2027, 1, 31),
        min_stay_days=7,
        max_stay_days=10,
        currency="PLN",
        upcoming_only=False,
    )
    assert len(mat) == 2

    # Combined historical trajectory for Jan 10 -> Jan 18 pair (560 -> 450 PLN)
    out_id = int(df.iloc[1]["outbound_flight_id"])
    ret_id = int(df.iloc[1]["return_flight_id"])
    pair_hist = analytics.get_round_trip_pair_history(out_id, ret_id)
    assert len(pair_hist) == 2
    assert list(pair_hist["total_price"]) == [560.0, 450.0]
    assert list(pair_hist["total_wdc_price"]) == [470.0, 360.0]

    # Coverage summary matches exact collected outbound/return date spans
    cov = analytics.get_round_trip_leg_coverage(
        origin_iata="WAW",
        destination_iata="TFS",
        date_from=date(2027, 1, 10),
        date_to=date(2027, 1, 31),
        currency="PLN",
        allowed_airlines=["W6", "W4", "W9"],
    )
    assert cov["outbound_count"] == 2
    assert cov["outbound_min_date"] == date(2027, 1, 10)
    assert cov["outbound_max_date"] == date(2027, 1, 14)
    assert cov["return_count"] == 4
    assert cov["return_min_date"] == date(2027, 1, 15)
    assert cov["return_max_date"] == date(2027, 1, 28)


def test_round_trip_evaluator_and_single_leg_target_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "rt_eval.db"
    models_dir = tmp_path / "models"
    repo = FlightRepository(db_path)

    rt_route = repo.add_or_update_route(
        RouteConfig(
            airline="WIZZ",
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=date(2027, 1, 10),
            date_to=date(2027, 1, 31),
            currency="PLN",
            target_max_price=420.0,
            trip_type=TripType.ROUND_TRIP,
            min_stay_days=7,
            max_stay_days=10,
        )
    )
    repo.insert_quotes(
        [
            FlightQuote(
                airline="W6",
                flight_number="W61491",
                origin_iata="WAW",
                destination_iata="TFS",
                departure_dt=datetime(2027, 1, 12, 8, 0, tzinfo=UTC),
                arrival_dt=datetime(2027, 1, 12, 14, 0, tzinfo=UTC),
                regular_price=210.0,
                currency="PLN",
            ),
            FlightQuote(
                airline="W6",
                flight_number="W61492",
                origin_iata="TFS",
                destination_iata="WAW",
                departure_dt=datetime(2027, 1, 20, 16, 0, tzinfo=UTC),
                arrival_dt=datetime(2027, 1, 20, 22, 0, tzinfo=UTC),
                regular_price=195.0,
                currency="PLN",
            ),
        ]
    )

    analytics = FlightAnalytics(db_path)
    predictor = PricePredictor(models_dir)

    # Single-leg prediction MUST NOT treat round-trip total budget (420 PLN) as a single-leg target!
    single_preds = predictor.predict_flights(analytics=analytics, routes=[rt_route])
    assert len(single_preds) == 2
    assert all("target" not in p.reason.lower() for p in single_preds)

    # Round-trip evaluation DOES apply the 420 PLN combined target (210 + 195 = 405 <= 420 -> BUY_NOW)
    options = evaluate_round_trip_options(
        analytics=analytics,
        predictor=predictor,
        route=rt_route,
        upcoming_only=False,
    )
    assert len(options) == 1
    assert options[0].total_price == 405.0
    assert options[0].stay_days == 8
    assert options[0].action == SignalAction.BUY_NOW
    assert "target" in options[0].reason.lower()

    # Verify Apprise message formatting
    title, body = AlertNotifier.format_round_trip_message(options[0])
    assert "ROUND-TRIP BUY_NOW" in title
    assert "WAW↔TFS" in title
    assert "405" in title
    assert "W61491" in body and "W61492" in body


async def test_collection_runner_scrapes_both_directions_and_deduplicates_rt_alerts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "rt_runner.db"
    repo = FlightRepository(db_path)
    settings = Settings(
        db_path=db_path,
        models_dir=tmp_path / "models",
        default_provider=ProviderMode.TRAVELPAYOUTS,
        alert_urls="json://example.invalid/hook",
    )
    now = datetime.now(UTC)
    d_from = (now + timedelta(days=20)).date()
    d_to = (now + timedelta(days=40)).date()

    repo.add_or_update_route(
        RouteConfig(
            airline="WIZZ",
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=d_from,
            date_to=d_to,
            currency="PLN",
            target_max_price=500.0,
            trip_type=TripType.ROUND_TRIP,
            min_stay_days=7,
            max_stay_days=10,
        )
    )

    fetched_legs: list[tuple[str, str, date, date]] = []

    class _BidirectionalFakeProvider:
        name = "travelpayouts"

        async def fetch_quotes(self, route: RouteConfig) -> list[FlightQuote]:
            fetched_legs.append(
                (route.origin_iata, route.destination_iata, route.date_from, route.date_to)
            )
            if route.origin_iata == "WAW":
                dep = datetime.combine(d_from + timedelta(days=2), datetime.min.time(), tzinfo=UTC) + timedelta(hours=8)
                return [
                    FlightQuote(
                        airline="W6",
                        flight_number="W61491",
                        origin_iata="WAW",
                        destination_iata="TFS",
                        departure_dt=dep,
                        arrival_dt=dep + timedelta(hours=5, minutes=45),
                        regular_price=220.0,
                        currency="PLN",
                        source_provider="travelpayouts",
                    )
                ]
            dep = datetime.combine(d_from + timedelta(days=10), datetime.min.time(), tzinfo=UTC) + timedelta(hours=16)
            return [
                FlightQuote(
                    airline="W6",
                    flight_number="W61492",
                    origin_iata="TFS",
                    destination_iata="WAW",
                    departure_dt=dep,
                    arrival_dt=dep + timedelta(hours=5, minutes=45),
                    regular_price=230.0,
                    currency="PLN",
                    source_provider="travelpayouts",
                )
            ]

    sent_titles: list[str] = []

    def _fake_send_rt(self, option) -> bool:
        title, _ = self.format_round_trip_message(option)
        sent_titles.append(title)
        return True

    monkeypatch.setattr(
        "flytracker.cloud.runner.create_provider",
        lambda mode, settings, repository=None: _BidirectionalFakeProvider(),
    )
    monkeypatch.setattr(AlertNotifier, "send_round_trip_alert", _fake_send_rt)

    summary1 = await run_collection_cycle(
        repository=repo,
        settings=settings,
        force_all=True,
        send_alerts=True,
        inter_route_jitter_seconds=(0.0, 0.0),
    )
    assert len(fetched_legs) == 2
    assert fetched_legs[0] == ("WAW", "TFS", d_from, d_to - timedelta(days=7))
    assert fetched_legs[1] == ("TFS", "WAW", d_from + timedelta(days=7), d_to)
    assert summary1.quotes_collected == 2
    assert summary1.snapshots_inserted == 2
    assert summary1.alerts_sent == 1
    assert len(sent_titles) == 1
    assert repo.get_stats()["round_trip_alerts"] == 1

    # Immediate re-run at same price -> suppressed by 12h round-trip alert cooldown
    summary2 = await run_collection_cycle(
        repository=repo,
        settings=settings,
        force_all=True,
        send_alerts=True,
        inter_route_jitter_seconds=(0.0, 0.0),
    )
    assert summary2.alerts_sent == 0
    assert len(sent_titles) == 1


def test_cli_round_trip_add_list_and_trips(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "cli_rt.db"
    models_dir = tmp_path / "models"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    get_settings.cache_clear()

    runner = CliRunner()
    wide_env = {"COLUMNS": "160"}
    res_add = runner.invoke(
        cli_app,
        [
            "route",
            "add",
            "WAW",
            "TFS",
            "2027-01-10",
            "2027-02-27",
            "--round-trip",
            "--min-days",
            "7",
            "--max-days",
            "10",
            "--target",
            "650",
        ],
        env=wide_env,
    )
    assert res_add.exit_code == 0, res_add.stdout
    assert "WAW <-> TFS" in res_add.stdout
    assert "7-10d" in res_add.stdout

    res_list = runner.invoke(cli_app, ["route", "list"], env=wide_env)
    assert res_list.exit_code == 0, res_list.stdout
    assert "Round-trip" in res_list.stdout

    # Populate matching outbound & return quotes and run `flytracker trips`
    repo = FlightRepository(db_path)
    repo.insert_quotes(
        [
            FlightQuote(
                airline="W6",
                flight_number="W61491",
                origin_iata="WAW",
                destination_iata="TFS",
                departure_dt=datetime(2027, 1, 12, 8, 0, tzinfo=UTC),
                arrival_dt=datetime(2027, 1, 12, 14, 0, tzinfo=UTC),
                regular_price=280.0,
                currency="PLN",
            ),
            FlightQuote(
                airline="W6",
                flight_number="W61492",
                origin_iata="TFS",
                destination_iata="WAW",
                departure_dt=datetime(2027, 1, 20, 16, 0, tzinfo=UTC),
                arrival_dt=datetime(2027, 1, 20, 22, 0, tzinfo=UTC),
                regular_price=290.0,
                currency="PLN",
            ),
        ]
    )

    res_trips = runner.invoke(cli_app, ["trips"], env=wide_env)
    assert res_trips.exit_code == 0, res_trips.stdout
    assert "570" in res_trips.stdout
    assert "8d" in res_trips.stdout
    assert "BUY_NOW" in res_trips.stdout
    get_settings.cache_clear()


def test_live_provider_preferred_over_cached_travelpayouts_within_24h(tmp_path: Path) -> None:
    db_path = tmp_path / "live_pref.db"
    repo = FlightRepository(db_path)
    analytics = FlightAnalytics(db_path)

    t0 = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
    out_dep = datetime(2027, 2, 1, 9, 50, tzinfo=UTC)
    ret_dep = datetime(2027, 2, 9, 16, 40, tzinfo=UTC)

    # Live fast_flights observes 543 PLN at t0; cached travelpayouts arrives 2h later with stale 490 PLN
    repo.insert_quotes(
        [
            FlightQuote(
                airline="W6",
                flight_number="W61495",
                origin_iata="WAW",
                destination_iata="TFS",
                departure_dt=out_dep,
                arrival_dt=out_dep + timedelta(hours=5, minutes=45),
                regular_price=543.0,
                currency="PLN",
                source_provider="fast_flights",
                scraped_at=t0,
            ),
            FlightQuote(
                airline="W6",
                flight_number="W61495",
                origin_iata="WAW",
                destination_iata="TFS",
                departure_dt=out_dep,
                arrival_dt=out_dep + timedelta(hours=5, minutes=45),
                regular_price=490.0,
                currency="PLN",
                source_provider="travelpayouts",
                scraped_at=t0 + timedelta(hours=2),
            ),
            FlightQuote(
                airline="W6",
                flight_number="W61496",
                origin_iata="TFS",
                destination_iata="WAW",
                departure_dt=ret_dep,
                arrival_dt=ret_dep + timedelta(hours=5, minutes=45),
                regular_price=400.0,
                currency="PLN",
                source_provider="fast_flights",
                scraped_at=t0,
            ),
        ]
    )

    # All three query layers must prefer live fast_flights (543 PLN) within 24h!
    snaps = repo.get_latest_flight_snapshots(origin_iata="WAW", destination_iata="TFS", upcoming_only=False)
    assert snaps[0]["regular_price"] == 543.0
    assert snaps[0]["source_provider"] == "fast_flights"

    feats = analytics.get_latest_features()
    out_feat = feats[feats["origin_iata"] == "WAW"].iloc[0]
    assert out_feat["regular_price"] == 543.0
    assert out_feat["source_provider"] == "fast_flights"

    rt_df = analytics.find_round_trip_options(
        origin_iata="WAW",
        destination_iata="TFS",
        date_from=date(2027, 2, 1),
        date_to=date(2027, 2, 20),
        min_stay_days=7,
        max_stay_days=10,
        currency="PLN",
        upcoming_only=False,
    )
    assert len(rt_df) == 1
    assert rt_df.iloc[0]["outbound_price"] == 543.0
    assert rt_df.iloc[0]["total_price"] == 943.0

    # Once a newer travelpayouts observation arrives >24h after live scrape, it takes over cleanly
    repo.insert_quotes(
        [
            FlightQuote(
                airline="W6",
                flight_number="W61495",
                origin_iata="WAW",
                destination_iata="TFS",
                departure_dt=out_dep,
                arrival_dt=out_dep + timedelta(hours=5, minutes=45),
                regular_price=510.0,
                currency="PLN",
                source_provider="travelpayouts",
                scraped_at=t0 + timedelta(hours=30),
            )
        ]
    )
    snaps_after = repo.get_latest_flight_snapshots(
        origin_iata="WAW", destination_iata="TFS", upcoming_only=False
    )
    assert snaps_after[0]["regular_price"] == 510.0
    assert snaps_after[0]["source_provider"] == "travelpayouts"

    rt_after = analytics.find_round_trip_options(
        origin_iata="WAW",
        destination_iata="TFS",
        date_from=date(2027, 2, 1),
        date_to=date(2027, 2, 20),
        min_stay_days=7,
        max_stay_days=10,
        currency="PLN",
        upcoming_only=False,
    )
    assert rt_after.iloc[0]["outbound_price"] == 510.0
    assert rt_after.iloc[0]["total_price"] == 910.0
