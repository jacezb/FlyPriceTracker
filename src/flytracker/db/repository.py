"""SQLite WAL repository with atomic backup helpers for Modal Volumes."""

from __future__ import annotations

import os
import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from flytracker.config import ProviderMode
from flytracker.models.domain import FlightQuote, RouteConfig, TripType, utc_now
from flytracker.models.schema import SCHEMA_SQL


def _to_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _from_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


class FlightRepository:
    """Transactional SQLite storage layer with WAL mode and Modal-safe backups."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            self._migrate_schema(conn)

    @staticmethod
    def _migrate_schema(conn: sqlite3.Connection) -> None:
        """Apply idempotent ALTER TABLE upgrades for pre-existing local & Modal SQLite DBs."""
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(tracked_routes)").fetchall()
        }
        if "trip_type" not in existing_cols:
            conn.execute(
                "ALTER TABLE tracked_routes ADD COLUMN trip_type TEXT NOT NULL DEFAULT 'one_way'"
            )
        if "min_stay_days" not in existing_cols:
            conn.execute("ALTER TABLE tracked_routes ADD COLUMN min_stay_days INTEGER")
        if "max_stay_days" not in existing_cols:
            conn.execute("ALTER TABLE tracked_routes ADD COLUMN max_stay_days INTEGER")

    @staticmethod
    def _row_to_route(row: sqlite3.Row) -> RouteConfig:
        keys = set(row.keys())
        raw_trip_type = row["trip_type"] if "trip_type" in keys and row["trip_type"] else "one_way"
        return RouteConfig(
            id=row["id"],
            airline=row["airline"],
            origin_iata=row["origin_iata"],
            destination_iata=row["destination_iata"],
            date_from=date.fromisoformat(row["date_from"]),
            date_to=date.fromisoformat(row["date_to"]),
            currency=row["currency"],
            provider_override=(
                ProviderMode(row["provider_override"]) if row["provider_override"] else None
            ),
            target_max_price=row["target_max_price"],
            trip_type=TripType(raw_trip_type),
            min_stay_days=row["min_stay_days"] if "min_stay_days" in keys else None,
            max_stay_days=row["max_stay_days"] if "max_stay_days" in keys else None,
            is_active=bool(row["is_active"]),
            last_scraped_at=_from_iso(row["last_scraped_at"]),
            next_scrape_at=_from_iso(row["next_scrape_at"]),
            created_at=_from_iso(row["created_at"]),
        )

    def add_or_update_route(self, route: RouteConfig) -> RouteConfig:
        """Insert a new tracked route or update its configuration on conflict."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tracked_routes (
                    airline, origin_iata, destination_iata, date_from, date_to,
                    currency, provider_override, target_max_price,
                    trip_type, min_stay_days, max_stay_days,
                    is_active, last_scraped_at, next_scrape_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(airline, origin_iata, destination_iata, date_from, date_to)
                DO UPDATE SET
                    currency = excluded.currency,
                    provider_override = excluded.provider_override,
                    target_max_price = excluded.target_max_price,
                    trip_type = excluded.trip_type,
                    min_stay_days = excluded.min_stay_days,
                    max_stay_days = excluded.max_stay_days,
                    is_active = excluded.is_active
                """,
                (
                    route.airline,
                    route.origin_iata,
                    route.destination_iata,
                    route.date_from.isoformat(),
                    route.date_to.isoformat(),
                    route.currency,
                    route.provider_override.value if route.provider_override else None,
                    route.target_max_price,
                    route.trip_type.value,
                    route.min_stay_days,
                    route.max_stay_days,
                    int(route.is_active),
                    _to_iso(route.last_scraped_at),
                    _to_iso(route.next_scrape_at),
                ),
            )
            row = conn.execute(
                """
                SELECT * FROM tracked_routes
                WHERE airline = ? AND origin_iata = ? AND destination_iata = ?
                  AND date_from = ? AND date_to = ?
                """,
                (
                    route.airline,
                    route.origin_iata,
                    route.destination_iata,
                    route.date_from.isoformat(),
                    route.date_to.isoformat(),
                ),
            ).fetchone()
        assert row is not None
        return self._row_to_route(row)

    def list_routes(self, active_only: bool = False) -> list[RouteConfig]:
        """List all tracked routes."""
        query = "SELECT * FROM tracked_routes"
        if active_only:
            query += " WHERE is_active = 1"
        query += " ORDER BY id ASC"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return [self._row_to_route(r) for r in rows]

    def get_route(self, route_id: int) -> RouteConfig | None:
        """Fetch a single tracked route by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tracked_routes WHERE id = ?",
                (route_id,),
            ).fetchone()
        return self._row_to_route(row) if row is not None else None

    def update_route(
        self,
        route_id: int,
        route: RouteConfig,
        *,
        reset_schedule: bool = False,
    ) -> RouteConfig:
        """Update an existing tracked route in place by primary key ID."""
        schedule_sql = ", next_scrape_at = NULL" if reset_schedule else ""
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    f"""
                    UPDATE tracked_routes
                    SET airline = ?,
                        origin_iata = ?,
                        destination_iata = ?,
                        date_from = ?,
                        date_to = ?,
                        currency = ?,
                        provider_override = ?,
                        target_max_price = ?,
                        trip_type = ?,
                        min_stay_days = ?,
                        max_stay_days = ?,
                        is_active = ?
                        {schedule_sql}
                    WHERE id = ?
                    """,
                    (
                        route.airline,
                        route.origin_iata,
                        route.destination_iata,
                        route.date_from.isoformat(),
                        route.date_to.isoformat(),
                        route.currency,
                        route.provider_override.value if route.provider_override else None,
                        route.target_max_price,
                        route.trip_type.value,
                        route.min_stay_days,
                        route.max_stay_days,
                        int(route.is_active),
                        route_id,
                    ),
                )
                if cur.rowcount == 0:
                    raise ValueError(f"Route #{route_id} not found.")
                row = conn.execute(
                    "SELECT * FROM tracked_routes WHERE id = ?",
                    (route_id,),
                ).fetchone()
        except sqlite3.IntegrityError as exc:
            raise ValueError(
                "Another tracked route already exists with the same airline, airports, and date window."
            ) from exc
        assert row is not None
        return self._row_to_route(row)

    def get_due_routes(self, now: datetime | None = None) -> list[RouteConfig]:
        """Return active routes whose next_scrape_at is unset or in the past."""
        now_iso = _to_iso(now or utc_now())
        today_iso = (now or utc_now()).date().isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM tracked_routes
                WHERE is_active = 1
                  AND date_to >= ?
                  AND (next_scrape_at IS NULL OR next_scrape_at <= ?)
                ORDER BY COALESCE(next_scrape_at, '1970-01-01T00:00:00Z') ASC
                """,
                (today_iso, now_iso),
            ).fetchall()
        return [self._row_to_route(r) for r in rows]

    def set_route_active(self, route_id: int, is_active: bool) -> None:
        """Pause or activate a tracked route."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE tracked_routes SET is_active = ? WHERE id = ?",
                (int(is_active), route_id),
            )

    def update_route_provider(self, route_id: int, provider: ProviderMode | None) -> None:
        """Update per-route provider override."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE tracked_routes SET provider_override = ? WHERE id = ?",
                (provider.value if provider else None, route_id),
            )

    def delete_route(self, route_id: int) -> None:
        """Remove a tracked route configuration."""
        with self._connect() as conn:
            conn.execute("DELETE FROM tracked_routes WHERE id = ?", (route_id,))

    def reset_database(self, *, keep_routes: bool = False) -> dict[str, int]:
        """Clear collected flights, snapshots, alerts, and optionally tracked routes.

        Returns counts of rows removed per table and compacts the SQLite file.
        """
        with self._connect() as conn:
            rt_alerts = conn.execute("DELETE FROM round_trip_alert_history").rowcount
            alerts = conn.execute("DELETE FROM alert_history").rowcount
            snapshots = conn.execute("DELETE FROM price_snapshots").rowcount
            flights = conn.execute("DELETE FROM flights").rowcount

            if keep_routes:
                routes_deleted = 0
                conn.execute(
                    "UPDATE tracked_routes SET last_scraped_at = NULL, next_scrape_at = NULL"
                )
                seq_tables = (
                    "round_trip_alert_history",
                    "alert_history",
                    "price_snapshots",
                    "flights",
                )
            else:
                routes_deleted = conn.execute("DELETE FROM tracked_routes").rowcount
                seq_tables = (
                    "round_trip_alert_history",
                    "alert_history",
                    "price_snapshots",
                    "flights",
                    "tracked_routes",
                )

            placeholders = ", ".join(["?"] * len(seq_tables))
            conn.execute(
                f"DELETE FROM sqlite_sequence WHERE name IN ({placeholders})",
                seq_tables,
            )

        # Compact database outside transaction
        compact_conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        try:
            compact_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            compact_conn.execute("VACUUM;")
        finally:
            compact_conn.close()

        return {
            "routes": int(routes_deleted),
            "flights": int(flights),
            "snapshots": int(snapshots),
            "alerts": int(alerts),
            "round_trip_alerts": int(rt_alerts),
        }

    def mark_route_scraped(
        self,
        route_id: int,
        scraped_at: datetime,
        next_scrape_at: datetime,
    ) -> None:
        """Record scrape completion and pre-computed jittered next_scrape_at."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tracked_routes
                SET last_scraped_at = ?, next_scrape_at = ?
                WHERE id = ?
                """,
                (_to_iso(scraped_at), _to_iso(next_scrape_at), route_id),
            )

    def insert_quotes(self, quotes: list[FlightQuote]) -> tuple[int, list[int]]:
        """Persist normalized flight quotes into flights & price_snapshots."""
        if not quotes:
            return 0, []

        inserted = 0
        affected_flight_ids: set[int] = set()
        with self._connect() as conn:
            for quote in quotes:
                dep_iso = _to_iso(quote.departure_dt)
                arr_iso = _to_iso(quote.arrival_dt)
                conn.execute(
                    """
                    INSERT INTO flights (
                        airline, flight_number, origin_iata, destination_iata,
                        departure_dt, arrival_dt
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(airline, flight_number, departure_dt)
                    DO UPDATE SET arrival_dt = excluded.arrival_dt
                    """,
                    (
                        quote.airline,
                        quote.flight_number,
                        quote.origin_iata,
                        quote.destination_iata,
                        dep_iso,
                        arr_iso,
                    ),
                )
                flight_row = conn.execute(
                    """
                    SELECT id FROM flights
                    WHERE airline = ? AND flight_number = ? AND departure_dt = ?
                    """,
                    (quote.airline, quote.flight_number, dep_iso),
                ).fetchone()
                assert flight_row is not None
                flight_id = int(flight_row["id"])
                affected_flight_ids.add(flight_id)

                conn.execute(
                    """
                    INSERT INTO price_snapshots (
                        flight_id, scraped_at, hours_before_departure,
                        regular_price, wdc_price, currency,
                        remaining_seats, fare_class, is_promo_active, source_provider
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        flight_id,
                        _to_iso(quote.scraped_at),
                        quote.hours_before_departure,
                        quote.regular_price,
                        quote.wdc_price,
                        quote.currency,
                        quote.remaining_seats,
                        quote.fare_class,
                        int(quote.is_promo_active),
                        quote.source_provider,
                    ),
                )
                inserted += 1

        return inserted, sorted(affected_flight_ids)

    def get_route_historical_min(
        self,
        origin_iata: str,
        destination_iata: str,
        currency: str,
    ) -> float | None:
        """Return lowest observed regular_price for a route in a given currency."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT MIN(ps.regular_price) AS min_price
                FROM price_snapshots ps
                JOIN flights f ON f.id = ps.flight_id
                WHERE f.origin_iata = ? AND f.destination_iata = ? AND ps.currency = ?
                """,
                (origin_iata.upper(), destination_iata.upper(), currency.upper()),
            ).fetchone()
        if not row or row["min_price"] is None:
            return None
        return float(row["min_price"])

    def get_latest_flight_snapshots(
        self,
        origin_iata: str | None = None,
        destination_iata: str | None = None,
        upcoming_only: bool = True,
    ) -> list[dict[str, Any]]:
        """Return the latest price snapshot per flight."""
        clauses: list[str] = []
        params: list[Any] = []
        if origin_iata:
            clauses.append("f.origin_iata = ?")
            params.append(origin_iata.upper())
        if destination_iata:
            clauses.append("f.destination_iata = ?")
            params.append(destination_iata.upper())
        if upcoming_only:
            clauses.append("f.departure_dt >= ?")
            params.append(_to_iso(utc_now()))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            WITH ranked AS (
                SELECT
                    f.id AS flight_id,
                    f.airline,
                    f.flight_number,
                    f.origin_iata,
                    f.destination_iata,
                    f.departure_dt,
                    f.arrival_dt,
                    ps.id AS snapshot_id,
                    ps.scraped_at,
                    ps.hours_before_departure,
                    ps.regular_price,
                    ps.wdc_price,
                    ps.currency,
                    ps.remaining_seats,
                    ps.fare_class,
                    ps.is_promo_active,
                    ps.source_provider,
                    MAX(ps.scraped_at) OVER (PARTITION BY f.id) AS max_scraped_at
                FROM flights f
                JOIN price_snapshots ps ON ps.flight_id = f.id
                {where_sql}
            ),
            chosen AS (
                SELECT
                    *,
                    ROW_NUMBER() OVER (
                        PARTITION BY flight_id
                        ORDER BY
                            CASE
                                WHEN source_provider IN (
                                    'fast_flights', 'serpapi', 'wizz_direct', 'wizz_llm_mcp', 'kiwi'
                                )
                                AND (julianday(max_scraped_at) - julianday(scraped_at)) <= 1.0
                                THEN 1
                                ELSE 0
                            END DESC,
                            scraped_at DESC,
                            snapshot_id DESC
                    ) AS rn
                FROM ranked
            )
            SELECT
                flight_id,
                airline,
                flight_number,
                origin_iata,
                destination_iata,
                departure_dt,
                arrival_dt,
                snapshot_id,
                scraped_at,
                hours_before_departure,
                regular_price,
                wdc_price,
                currency,
                remaining_seats,
                fare_class,
                is_promo_active,
                source_provider
            FROM chosen
            WHERE rn = 1
            ORDER BY departure_dt ASC
        """
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def was_alert_sent_recently(
        self,
        flight_id: int,
        action: str,
        current_price: float,
        cooldown_hours: int = 12,
    ) -> bool:
        """Check whether an alert was sent within cooldown unless price dropped >=5% further."""
        cutoff = _to_iso(utc_now() - timedelta(hours=cooldown_hours))
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT triggered_price, sent_at
                FROM alert_history
                WHERE flight_id = ? AND action = ? AND sent_at >= ?
                ORDER BY sent_at DESC
                LIMIT 1
                """,
                (flight_id, action, cutoff),
            ).fetchone()
        if not row:
            return False
        previous_price = float(row["triggered_price"])
        # Allow a fresh alert if price dropped meaningfully (>5%) since last alert
        return current_price > previous_price * 0.95

    def record_alert(
        self,
        flight_id: int,
        action: str,
        triggered_price: float,
        currency: str,
        reason: str,
    ) -> None:
        """Insert an alert record for cooldown tracking and auditability."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO alert_history (
                    flight_id, sent_at, action, triggered_price, currency, reason
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (flight_id, _to_iso(utc_now()), action, triggered_price, currency, reason),
            )

    def was_round_trip_alert_sent_recently(
        self,
        outbound_flight_id: int,
        return_flight_id: int,
        action: str,
        current_total_price: float,
        cooldown_hours: int = 12,
    ) -> bool:
        """Check round-trip alert cooldown unless combined fare dropped >5% further."""
        cutoff = _to_iso(utc_now() - timedelta(hours=cooldown_hours))
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT triggered_price, sent_at
                FROM round_trip_alert_history
                WHERE outbound_flight_id = ?
                  AND return_flight_id = ?
                  AND action = ?
                  AND sent_at >= ?
                ORDER BY sent_at DESC
                LIMIT 1
                """,
                (outbound_flight_id, return_flight_id, action, cutoff),
            ).fetchone()
        if not row:
            return False
        previous_price = float(row["triggered_price"])
        return current_total_price > previous_price * 0.95

    def record_round_trip_alert(
        self,
        outbound_flight_id: int,
        return_flight_id: int,
        action: str,
        triggered_price: float,
        currency: str,
        reason: str,
        route_id: int | None = None,
    ) -> None:
        """Insert a round-trip alert record for cooldown tracking and auditability."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO round_trip_alert_history (
                    route_id, outbound_flight_id, return_flight_id,
                    sent_at, action, triggered_price, currency, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    route_id,
                    outbound_flight_id,
                    return_flight_id,
                    _to_iso(utc_now()),
                    action,
                    triggered_price,
                    currency,
                    reason,
                ),
            )

    def get_stats(self) -> dict[str, int]:
        """Return basic row counts across all tables."""
        with self._connect() as conn:
            routes = conn.execute("SELECT COUNT(*) FROM tracked_routes").fetchone()[0]
            active_routes = conn.execute(
                "SELECT COUNT(*) FROM tracked_routes WHERE is_active = 1"
            ).fetchone()[0]
            flights = conn.execute("SELECT COUNT(*) FROM flights").fetchone()[0]
            snapshots = conn.execute("SELECT COUNT(*) FROM price_snapshots").fetchone()[0]
            alerts = conn.execute("SELECT COUNT(*) FROM alert_history").fetchone()[0]
            rt_alerts = conn.execute(
                "SELECT COUNT(*) FROM round_trip_alert_history"
            ).fetchone()[0]
        return {
            "routes": int(routes),
            "active_routes": int(active_routes),
            "flights": int(flights),
            "snapshots": int(snapshots),
            "alerts": int(alerts),
            "round_trip_alerts": int(rt_alerts),
        }

    def atomic_backup_to(self, target_path: Path | str) -> Path:
        """Safely checkpoint and backup SQLite DB to a target path (e.g. Modal Volume).

        Uses SQLite's native `.backup()` API into a temporary staging file and atomically
        replaces the target file, eliminating `-wal`/`-shm` locking issues on network volumes.
        """
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_suffix(target.suffix + ".tmp")

        src = sqlite3.connect(self.db_path, timeout=30.0)
        dst = sqlite3.connect(staging)
        try:
            src.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            src.backup(dst)
        finally:
            dst.close()
            src.close()

        os.replace(staging, target)
        return target

    @staticmethod
    def copy_from_volume(volume_db_path: Path | str, scratch_path: Path | str) -> Path:
        """Copy SQLite file from a network volume to local container scratch NVMe."""
        src = Path(volume_db_path)
        dst = Path(scratch_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.exists():
            shutil.copy2(src, dst)
        return dst

    def merge_from(self, source_db_path: Path | str) -> dict[str, int]:
        """Non-destructively merge routes, flights, snapshots, and alerts from another SQLite DB.

        Preserves all locally collected data (e.g. local `fast_flights` scrapes), remaps
        `flight_id` foreign keys by natural flight identity `(airline, flight_number, departure_dt)`,
        and deduplicates snapshots/alerts so repeated syncs are 100% idempotent.
        """
        src_path = Path(source_db_path)
        if not src_path.exists():
            return {"routes": 0, "flights": 0, "snapshots": 0, "alerts": 0, "round_trip_alerts": 0}

        src = sqlite3.connect(src_path, timeout=30.0)
        src.row_factory = sqlite3.Row
        added = {"routes": 0, "flights": 0, "snapshots": 0, "alerts": 0, "round_trip_alerts": 0}

        try:
            src_tables = {
                row[0]
                for row in src.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }

            with self._connect() as dst:
                # 1. Merge tracked_routes (insert missing routes; keep local config, advance newer scrape timestamps)
                if "tracked_routes" in src_tables:
                    src_route_cols = {
                        r["name"]
                        for r in src.execute("PRAGMA table_info(tracked_routes)").fetchall()
                    }
                    for r in src.execute("SELECT * FROM tracked_routes").fetchall():
                        existing = dst.execute(
                            """
                            SELECT id, last_scraped_at FROM tracked_routes
                            WHERE airline = ? AND origin_iata = ? AND destination_iata = ?
                              AND date_from = ? AND date_to = ?
                            """,
                            (
                                r["airline"],
                                r["origin_iata"],
                                r["destination_iata"],
                                r["date_from"],
                                r["date_to"],
                            ),
                        ).fetchone()
                        if existing is None:
                            dst.execute(
                                """
                                INSERT INTO tracked_routes (
                                    airline, origin_iata, destination_iata, date_from, date_to,
                                    currency, provider_override, target_max_price,
                                    trip_type, min_stay_days, max_stay_days,
                                    is_active, last_scraped_at, next_scrape_at, created_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    r["airline"],
                                    r["origin_iata"],
                                    r["destination_iata"],
                                    r["date_from"],
                                    r["date_to"],
                                    r["currency"],
                                    r["provider_override"],
                                    r["target_max_price"],
                                    r["trip_type"] if "trip_type" in src_route_cols and r["trip_type"] else "one_way",
                                    r["min_stay_days"] if "min_stay_days" in src_route_cols else None,
                                    r["max_stay_days"] if "max_stay_days" in src_route_cols else None,
                                    r["is_active"],
                                    r["last_scraped_at"],
                                    r["next_scrape_at"],
                                    r["created_at"],
                                ),
                            )
                            added["routes"] += 1
                        else:
                            src_last = r["last_scraped_at"]
                            dst_last = existing["last_scraped_at"]
                            if src_last and (not dst_last or src_last > dst_last):
                                dst.execute(
                                    """
                                    UPDATE tracked_routes
                                    SET last_scraped_at = ?, next_scrape_at = ?
                                    WHERE id = ?
                                    """,
                                    (src_last, r["next_scrape_at"], existing["id"]),
                                )

                # 2. Merge flights and build remote_flight_id -> local_flight_id map
                flight_id_map: dict[int, int] = {}
                if "flights" in src_tables:
                    existing_flights = {
                        (row["airline"], row["flight_number"], row["departure_dt"]): int(row["id"])
                        for row in dst.execute(
                            "SELECT id, airline, flight_number, departure_dt FROM flights"
                        ).fetchall()
                    }
                    for f in src.execute("SELECT * FROM flights").fetchall():
                        key = (f["airline"], f["flight_number"], f["departure_dt"])
                        if key in existing_flights:
                            local_fid = existing_flights[key]
                        else:
                            cur = dst.execute(
                                """
                                INSERT INTO flights (
                                    airline, flight_number, origin_iata, destination_iata,
                                    departure_dt, arrival_dt
                                ) VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    f["airline"],
                                    f["flight_number"],
                                    f["origin_iata"],
                                    f["destination_iata"],
                                    f["departure_dt"],
                                    f["arrival_dt"],
                                ),
                            )
                            assert cur.lastrowid is not None
                            local_fid = int(cur.lastrowid)
                            existing_flights[key] = local_fid
                            added["flights"] += 1
                        flight_id_map[int(f["id"])] = local_fid

                # 3. Merge price_snapshots (deduplicated by natural identity)
                if "price_snapshots" in src_tables and flight_id_map:
                    existing_snaps = {
                        (
                            int(row["flight_id"]),
                            str(row["scraped_at"]),
                            str(row["source_provider"]),
                            float(row["regular_price"]),
                            str(row["currency"]),
                        )
                        for row in dst.execute(
                            """
                            SELECT flight_id, scraped_at, source_provider, regular_price, currency
                            FROM price_snapshots
                            """
                        ).fetchall()
                    }
                    for ps in src.execute("SELECT * FROM price_snapshots").fetchall():
                        local_fid = flight_id_map.get(int(ps["flight_id"]))
                        if local_fid is None:
                            continue
                        snap_key = (
                            local_fid,
                            str(ps["scraped_at"]),
                            str(ps["source_provider"]),
                            float(ps["regular_price"]),
                            str(ps["currency"]),
                        )
                        if snap_key in existing_snaps:
                            continue
                        dst.execute(
                            """
                            INSERT INTO price_snapshots (
                                flight_id, scraped_at, hours_before_departure,
                                regular_price, wdc_price, currency,
                                remaining_seats, fare_class, is_promo_active, source_provider
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                local_fid,
                                ps["scraped_at"],
                                ps["hours_before_departure"],
                                ps["regular_price"],
                                ps["wdc_price"],
                                ps["currency"],
                                ps["remaining_seats"],
                                ps["fare_class"],
                                ps["is_promo_active"],
                                ps["source_provider"],
                            ),
                        )
                        existing_snaps.add(snap_key)
                        added["snapshots"] += 1

                # 4. Merge alert_history (deduplicated)
                if "alert_history" in src_tables and flight_id_map:
                    existing_alerts = {
                        (
                            int(row["flight_id"]),
                            str(row["sent_at"]),
                            str(row["action"]),
                            float(row["triggered_price"]),
                        )
                        for row in dst.execute(
                            "SELECT flight_id, sent_at, action, triggered_price FROM alert_history"
                        ).fetchall()
                    }
                    for a in src.execute("SELECT * FROM alert_history").fetchall():
                        local_fid = flight_id_map.get(int(a["flight_id"]))
                        if local_fid is None:
                            continue
                        akey = (
                            local_fid,
                            str(a["sent_at"]),
                            str(a["action"]),
                            float(a["triggered_price"]),
                        )
                        if akey in existing_alerts:
                            continue
                        dst.execute(
                            """
                            INSERT INTO alert_history (
                                flight_id, sent_at, action, triggered_price, currency, reason
                            ) VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (
                                local_fid,
                                a["sent_at"],
                                a["action"],
                                a["triggered_price"],
                                a["currency"],
                                a["reason"],
                            ),
                        )
                        existing_alerts.add(akey)
                        added["alerts"] += 1

                # 5. Merge round_trip_alert_history (if present in source, deduplicated)
                if "round_trip_alert_history" in src_tables and flight_id_map:
                    existing_rt_alerts = {
                        (
                            int(row["outbound_flight_id"]),
                            int(row["return_flight_id"]),
                            str(row["sent_at"]),
                            str(row["action"]),
                            float(row["triggered_price"]),
                        )
                        for row in dst.execute(
                            """
                            SELECT outbound_flight_id, return_flight_id, sent_at, action, triggered_price
                            FROM round_trip_alert_history
                            """
                        ).fetchall()
                    }
                    for rta in src.execute("SELECT * FROM round_trip_alert_history").fetchall():
                        local_out = flight_id_map.get(int(rta["outbound_flight_id"]))
                        local_ret = flight_id_map.get(int(rta["return_flight_id"]))
                        if local_out is None or local_ret is None:
                            continue
                        rt_key = (
                            local_out,
                            local_ret,
                            str(rta["sent_at"]),
                            str(rta["action"]),
                            float(rta["triggered_price"]),
                        )
                        if rt_key in existing_rt_alerts:
                            continue
                        dst.execute(
                            """
                            INSERT INTO round_trip_alert_history (
                                route_id, outbound_flight_id, return_flight_id,
                                sent_at, action, triggered_price, currency, reason
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                None,
                                local_out,
                                local_ret,
                                rta["sent_at"],
                                rta["action"],
                                rta["triggered_price"],
                                rta["currency"],
                                rta["reason"],
                            ),
                        )
                        existing_rt_alerts.add(rt_key)
                        added["round_trip_alerts"] += 1
        finally:
            src.close()

        return added

