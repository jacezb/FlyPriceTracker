"""Unit tests for SQLite repository, Modal atomic backups, and adaptive jitter scheduler."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from flytracker.cloud.scheduler import compute_next_scrape_at
from flytracker.config import ProviderMode
from flytracker.db.repository import FlightRepository
from flytracker.models.domain import FlightQuote, RouteConfig, TripType


def test_route_crud_and_due_filtering(tmp_path: Path) -> None:
    repo = FlightRepository(tmp_path / "test.db")
    now = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)

    saved = repo.add_or_update_route(
        RouteConfig(
            origin_iata="WAW",
            destination_iata="LTN",
            date_from=now.date() + timedelta(days=10),
            date_to=now.date() + timedelta(days=20),
            provider_override=ProviderMode.SERPAPI,
            target_max_price=180.0,
        )
    )
    assert saved.id is not None
    due = repo.get_due_routes(now=now)
    assert len(due) == 1

    repo.mark_route_scraped(saved.id, scraped_at=now, next_scrape_at=now + timedelta(hours=5))
    assert repo.get_due_routes(now=now + timedelta(hours=2)) == []
    assert len(repo.get_due_routes(now=now + timedelta(hours=6))) == 1


def test_modal_atomic_backup_and_copy(tmp_path: Path) -> None:
    scratch_db = tmp_path / "scratch.db"
    volume_db = tmp_path / "vol" / "flytracker.db"
    repo = FlightRepository(scratch_db)

    dep = datetime(2026, 12, 20, 6, 30, tzinfo=UTC)
    inserted, ids = repo.insert_quotes(
        [
            FlightQuote(
                airline="W6",
                flight_number="W61301",
                origin_iata="WAW",
                destination_iata="LTN",
                departure_dt=dep,
                arrival_dt=dep + timedelta(hours=2),
                regular_price=199.0,
                currency="PLN",
            )
        ]
    )
    assert inserted == 1
    assert len(ids) == 1

    # Atomic backup to simulated Modal Volume
    repo.atomic_backup_to(volume_db)
    assert volume_db.exists()

    # Copy back into a fresh container scratch path and verify integrity
    restored_scratch = FlightRepository.copy_from_volume(volume_db, tmp_path / "scratch2.db")
    repo2 = FlightRepository(restored_scratch)
    assert repo2.get_stats()["snapshots"] == 1


def test_alert_cooldown_allows_meaningful_price_drop(tmp_path: Path) -> None:
    repo = FlightRepository(tmp_path / "alerts.db")
    dep = datetime(2026, 12, 20, 6, 30, tzinfo=UTC)
    _, ids = repo.insert_quotes(
        [
            FlightQuote(
                airline="W6",
                flight_number="W61301",
                origin_iata="WAW",
                destination_iata="LTN",
                departure_dt=dep,
                arrival_dt=dep + timedelta(hours=2),
                regular_price=200.0,
                currency="PLN",
            )
        ]
    )
    fid = ids[0]
    repo.record_alert(fid, "BUY_NOW", 200.0, "PLN", "Target met")

    # Same price within cooldown -> suppressed
    assert repo.was_alert_sent_recently(fid, "BUY_NOW", 198.0, cooldown_hours=12) is True
    # Significant >5% further drop -> allowed!
    assert repo.was_alert_sent_recently(fid, "BUY_NOW", 180.0, cooldown_hours=12) is False


def test_adaptive_scheduler_intervals() -> None:
    now = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
    rng = random.Random(123)

    far_route = RouteConfig(
        origin_iata="WAW",
        destination_iata="BCN",
        date_from=now.date() + timedelta(days=120),
        date_to=now.date() + timedelta(days=130),
    )
    near_route = RouteConfig(
        origin_iata="WAW",
        destination_iata="LTN",
        date_from=now.date() + timedelta(days=4),
        date_to=now.date() + timedelta(days=8),
    )

    far_next = compute_next_scrape_at(far_route, now=now, rng=rng)
    near_next = compute_next_scrape_at(near_route, now=now, rng=rng)

    far_hours = (far_next - now).total_seconds() / 3600.0
    near_hours = (near_next - now).total_seconds() / 3600.0
    assert 19.0 <= far_hours <= 21.0
    assert 2.0 <= near_hours <= 3.0


def test_update_route_in_place_conflict_and_reset_database(tmp_path: Path) -> None:
    repo = FlightRepository(tmp_path / "crud_reset.db")
    now = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)

    r1 = repo.add_or_update_route(
        RouteConfig(
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=now.date() + timedelta(days=10),
            date_to=now.date() + timedelta(days=30),
            target_max_price=250.0,
        )
    )
    r2 = repo.add_or_update_route(
        RouteConfig(
            origin_iata="WAW",
            destination_iata="LTN",
            date_from=now.date() + timedelta(days=10),
            date_to=now.date() + timedelta(days=30),
        )
    )
    assert r1.id is not None and r2.id is not None
    repo.mark_route_scraped(r1.id, scraped_at=now, next_scrape_at=now + timedelta(hours=6))

    # Update r1 in place: extend date_to and switch to round-trip (must NOT create a duplicate row!)
    updated = repo.update_route(
        r1.id,
        RouteConfig(
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=now.date() + timedelta(days=10),
            date_to=now.date() + timedelta(days=45),
            target_max_price=680.0,
            trip_type=TripType.ROUND_TRIP,
            min_stay_days=7,
            max_stay_days=10,
        ),
        reset_schedule=True,
    )
    assert updated.id == r1.id
    assert len(repo.list_routes()) == 2
    assert updated.is_round_trip is True
    assert updated.min_stay_days == 7
    assert updated.max_stay_days == 10
    assert updated.next_scrape_at is None

    # Colliding with r2's unique key raises ValueError
    with pytest.raises(ValueError, match="already exists"):
        repo.update_route(
            r1.id,
            RouteConfig(
                origin_iata="WAW",
                destination_iata="LTN",
                date_from=r2.date_from,
                date_to=r2.date_to,
            ),
        )

    # Non-existent route ID raises ValueError
    with pytest.raises(ValueError, match="not found"):
        repo.update_route(9999, updated)

    # Insert a quote and test reset_database(keep_routes=True) then full reset_database()
    dep = now + timedelta(days=15)
    repo.insert_quotes(
        [
            FlightQuote(
                airline="W6",
                flight_number="W61491",
                origin_iata="WAW",
                destination_iata="TFS",
                departure_dt=dep,
                arrival_dt=dep + timedelta(hours=5),
                regular_price=240.0,
                currency="PLN",
            )
        ]
    )
    assert repo.get_stats()["snapshots"] == 1

    removed_keep = repo.reset_database(keep_routes=True)
    assert removed_keep["routes"] == 0
    assert removed_keep["flights"] == 1
    assert removed_keep["snapshots"] == 1
    assert repo.get_stats()["routes"] == 2
    assert repo.get_stats()["snapshots"] == 0

    removed_all = repo.reset_database(keep_routes=False)
    assert removed_all["routes"] == 2
    assert repo.get_stats()["routes"] == 0


def test_merge_from_preserves_local_scrapes_and_is_idempotent(tmp_path: Path) -> None:
    local_db = tmp_path / "local.db"
    cloud_db = tmp_path / "cloud.db"
    local_repo = FlightRepository(local_db)
    cloud_repo = FlightRepository(cloud_db)

    now = datetime(2026, 11, 28, 18, 0, tzinfo=UTC)
    d_from = now.date() + timedelta(days=30)
    d_to = now.date() + timedelta(days=60)

    # Local DB has route #1 + a local fast_flights quote
    local_repo.add_or_update_route(
        RouteConfig(
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=d_from,
            date_to=d_to,
            trip_type=TripType.ROUND_TRIP,
            min_stay_days=7,
            max_stay_days=10,
        )
    )
    dep_local = datetime.combine(d_from + timedelta(days=15), datetime.min.time(), tzinfo=UTC) + timedelta(hours=10)
    local_repo.insert_quotes(
        [
            FlightQuote(
                airline="W6",
                flight_number="W6WAWTFS1050",
                origin_iata="WAW",
                destination_iata="TFS",
                departure_dt=dep_local,
                arrival_dt=dep_local + timedelta(hours=5),
                regular_price=559.0,
                currency="PLN",
                source_provider="fast_flights",
                scraped_at=now,
            )
        ]
    )

    # Cloud DB has route #1 + route #2 + travelpayouts quote (different autoincrement flight_id!)
    cloud_repo.add_or_update_route(
        RouteConfig(
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=d_from,
            date_to=d_to,
            trip_type=TripType.ROUND_TRIP,
            min_stay_days=7,
            max_stay_days=10,
        )
    )
    cloud_repo.add_or_update_route(
        RouteConfig(
            origin_iata="WAW",
            destination_iata="LTN",
            date_from=d_from,
            date_to=d_to,
        )
    )
    dep_cloud = datetime.combine(d_from + timedelta(days=2), datetime.min.time(), tzinfo=UTC) + timedelta(hours=9)
    cloud_repo.insert_quotes(
        [
            FlightQuote(
                airline="W6",
                flight_number="W61495",
                origin_iata="WAW",
                destination_iata="TFS",
                departure_dt=dep_cloud,
                arrival_dt=dep_cloud + timedelta(hours=5),
                regular_price=349.0,
                currency="PLN",
                source_provider="travelpayouts",
                scraped_at=now - timedelta(hours=1),
            )
        ]
    )

    # First merge brings in cloud route #2 + travelpayouts quote while keeping local fast_flights quote
    stats1 = local_repo.merge_from(cloud_db)
    assert stats1["routes"] == 1
    assert stats1["flights"] == 1
    assert stats1["snapshots"] == 1

    latest = local_repo.get_latest_flight_snapshots(upcoming_only=False)
    providers = {row["source_provider"] for row in latest}
    assert providers == {"fast_flights", "travelpayouts"}
    assert len(local_repo.list_routes()) == 2

    # Second merge is 100% idempotent (zero duplicate rows!)
    stats2 = local_repo.merge_from(cloud_db)
    assert stats2 == {"routes": 0, "flights": 0, "snapshots": 0, "alerts": 0, "round_trip_alerts": 0}
    assert local_repo.get_stats()["snapshots"] == 2

