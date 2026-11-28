"""DuckDB analytical engine for time-series flight price feature extraction."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from flytracker.models.domain import utc_now

LIVE_PROVIDERS = ("fast_flights", "serpapi", "wizz_direct", "wizz_llm_mcp", "kiwi")
_LIVE_PROVIDERS_SQL = ", ".join(f"'{p}'" for p in LIVE_PROVIDERS)
LIVE_PREFERENCE_WINDOW_HOURS = 24


class FlightAnalytics:
    """Columnar DuckDB query layer over the local SQLite database.

    Uses DuckDB in-memory engine fed from SQLite tables so it works identically both
    online and in air-gapped/sandbox environments without requiring remote extension downloads.
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def _duck_conn(self) -> Iterator[duckdb.DuckDBPyConnection]:
        con = duckdb.connect(database=":memory:")
        sqlite_con = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            existing_tables = {
                row[0]
                for row in sqlite_con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            for table in (
                "tracked_routes",
                "flights",
                "price_snapshots",
                "alert_history",
                "round_trip_alert_history",
            ):
                if table in existing_tables:
                    df = pd.read_sql_query(f"SELECT * FROM {table}", sqlite_con)
                    con.register(table, df)
            yield con
        finally:
            sqlite_con.close()
            con.close()

    def get_enriched_snapshots(self) -> pd.DataFrame:
        """Compute DuckDB OLAP window features across all price snapshots."""
        query = """
            WITH base AS (
                SELECT
                    ps.id AS snapshot_id,
                    ps.flight_id,
                    f.airline,
                    f.flight_number,
                    f.origin_iata,
                    f.destination_iata,
                    CAST(f.departure_dt AS TIMESTAMPTZ) AS departure_dt,
                    CAST(f.arrival_dt AS TIMESTAMPTZ) AS arrival_dt,
                    CAST(ps.scraped_at AS TIMESTAMPTZ) AS scraped_at,
                    ps.hours_before_departure,
                    ps.hours_before_departure / 24.0 AS days_before_departure,
                    ps.regular_price,
                    ps.wdc_price,
                    ps.currency,
                    ps.remaining_seats,
                    ps.fare_class,
                    ps.is_promo_active,
                    ps.source_provider
                FROM price_snapshots ps
                JOIN flights f ON f.id = ps.flight_id
            ),
            flight_windows AS (
                SELECT
                    *,
                    LAG(regular_price, 1) OVER (
                        PARTITION BY flight_id ORDER BY scraped_at, snapshot_id
                    ) AS prev_price,
                    MIN(regular_price) OVER (
                        PARTITION BY flight_id ORDER BY scraped_at, snapshot_id
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS flight_min_so_far,
                    MAX(regular_price) OVER (
                        PARTITION BY flight_id ORDER BY scraped_at, snapshot_id
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS flight_max_so_far,
                    AVG(regular_price) OVER (
                        PARTITION BY flight_id ORDER BY scraped_at, snapshot_id
                        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
                    ) AS rolling_avg_7obs,
                    STDDEV_SAMP(regular_price) OVER (
                        PARTITION BY flight_id ORDER BY scraped_at, snapshot_id
                        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
                    ) AS rolling_std_7obs,
                    COUNT(*) OVER (
                        PARTITION BY flight_id ORDER BY scraped_at, snapshot_id
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS flight_obs_count,
                    MIN(regular_price) OVER (
                        PARTITION BY flight_id ORDER BY scraped_at, snapshot_id
                        ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING
                    ) AS future_min_price,
                    COUNT(*) OVER (
                        PARTITION BY flight_id ORDER BY scraped_at, snapshot_id
                        ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING
                    ) AS future_obs_count
                FROM base
            ),
            route_stats AS (
                SELECT
                    origin_iata,
                    destination_iata,
                    currency,
                    MEDIAN(regular_price) AS route_median_price,
                    QUANTILE_CONT(regular_price, 0.15) AS route_p15_price,
                    QUANTILE_CONT(regular_price, 0.25) AS route_p25_price,
                    QUANTILE_CONT(regular_price, 0.75) AS route_p75_price,
                    AVG(regular_price) AS route_mean_price,
                    STDDEV_SAMP(regular_price) AS route_std_price,
                    COUNT(*) AS route_obs_count
                FROM base
                GROUP BY origin_iata, destination_iata, currency
            )
            SELECT
                fw.*,
                rs.route_median_price,
                rs.route_p15_price,
                rs.route_p25_price,
                rs.route_p75_price,
                rs.route_mean_price,
                rs.route_std_price,
                rs.route_obs_count,
                CASE
                    WHEN fw.prev_price IS NOT NULL AND fw.prev_price > 0
                    THEN (fw.regular_price - fw.prev_price) / fw.prev_price
                    ELSE 0.0
                END AS pct_change_prev,
                CASE
                    WHEN fw.flight_min_so_far > 0
                    THEN (fw.regular_price - fw.flight_min_so_far) / fw.flight_min_so_far
                    ELSE 0.0
                END AS pct_above_flight_min,
                CASE
                    WHEN rs.route_std_price IS NOT NULL AND rs.route_std_price > 0
                    THEN (fw.regular_price - rs.route_mean_price) / rs.route_std_price
                    ELSE 0.0
                END AS route_price_zscore
            FROM flight_windows fw
            LEFT JOIN route_stats rs
                ON fw.origin_iata = rs.origin_iata
                AND fw.destination_iata = rs.destination_iata
                AND fw.currency = rs.currency
            ORDER BY fw.flight_id, fw.scraped_at, fw.snapshot_id
        """
        with self._duck_conn() as con:
            return con.execute(query).df()

    def get_latest_features(self, flight_ids: list[int] | None = None) -> pd.DataFrame:
        """Return authoritative latest enriched snapshot per flight.

        Prefers a live-provider snapshot (`fast_flights`, `serpapi`, `wizz_direct`, etc.) over
        cached `travelpayouts` when the live observation is within 24 hours of the flight's
        newest snapshot.
        """
        df = self.get_enriched_snapshots()
        if df.empty:
            return df
        work = df.copy()
        work["_scraped_ts"] = pd.to_datetime(work["scraped_at"], utc=True)
        max_ts = work.groupby("flight_id")["_scraped_ts"].transform("max")
        is_recent_live = work["source_provider"].isin(LIVE_PROVIDERS) & (
            (max_ts - work["_scraped_ts"]).dt.total_seconds()
            <= LIVE_PREFERENCE_WINDOW_HOURS * 3600
        )
        work["_pref_rank"] = is_recent_live.astype(int)
        latest = (
            work.sort_values(["flight_id", "_pref_rank", "_scraped_ts", "snapshot_id"])
            .groupby("flight_id", as_index=False)
            .tail(1)
            .drop(columns=["_scraped_ts", "_pref_rank"])
        )
        if flight_ids is not None:
            latest = latest[latest["flight_id"].isin(flight_ids)]
        return latest.reset_index(drop=True)

    def get_flight_history(self, flight_id: int) -> pd.DataFrame:
        """Return full price trajectory for a single flight."""
        query = """
            SELECT
                ps.scraped_at,
                ps.hours_before_departure / 24.0 AS days_before_departure,
                ps.regular_price,
                ps.wdc_price,
                ps.currency,
                ps.remaining_seats,
                ps.is_promo_active,
                ps.source_provider
            FROM price_snapshots ps
            WHERE ps.flight_id = ?
            ORDER BY ps.scraped_at ASC, ps.id ASC
        """
        with self._duck_conn() as con:
            return con.execute(query, [flight_id]).df()

    def get_booking_curve(self, origin_iata: str, destination_iata: str) -> pd.DataFrame:
        """Aggregate price distribution by days_before_departure for a route."""
        query = """
            SELECT
                CAST(FLOOR(ps.hours_before_departure / 24.0) AS INTEGER) AS days_before_departure,
                COUNT(*) AS sample_count,
                QUANTILE_CONT(ps.regular_price, 0.10) AS p10_price,
                MEDIAN(ps.regular_price) AS median_price,
                QUANTILE_CONT(ps.regular_price, 0.90) AS p90_price,
                MIN(ps.regular_price) AS min_price
            FROM price_snapshots ps
            JOIN flights f ON f.id = ps.flight_id
            WHERE f.origin_iata = ? AND f.destination_iata = ?
            GROUP BY 1
            ORDER BY 1 DESC
        """
        with self._duck_conn() as con:
            return con.execute(query, [origin_iata.upper(), destination_iata.upper()]).df()

    def get_provider_comparison(self) -> pd.DataFrame:
        """Summarize snapshot coverage and average fares per acquisition provider."""
        query = """
            SELECT
                source_provider,
                COUNT(*) AS snapshots,
                COUNT(DISTINCT flight_id) AS unique_flights,
                ROUND(AVG(regular_price), 2) AS avg_regular_price,
                ROUND(AVG(wdc_price), 2) AS avg_wdc_price,
                COUNT(remaining_seats) AS snapshots_with_seats
            FROM price_snapshots
            GROUP BY source_provider
            ORDER BY snapshots DESC
        """
        with self._duck_conn() as con:
            return con.execute(query).df()

    def find_round_trip_options(
        self,
        origin_iata: str,
        destination_iata: str,
        date_from: date,
        date_to: date,
        min_stay_days: int,
        max_stay_days: int,
        currency: str | None = None,
        allowed_airlines: list[str] | None = None,
        upcoming_only: bool = True,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Find all valid (outbound, return) ticket combinations within period and stay range.

        Enforces:
        - Whole journey inside `[date_from, date_to]`
        - `min_stay_days <= (return_date - outbound_date).days <= max_stay_days`
        - Physical validity (`return_departure_dt > outbound_arrival_dt`)
        - Matching currency across both legs
        """
        origin = origin_iata.strip().upper()
        dest = destination_iata.strip().upper()

        with self._duck_conn() as con:
            counts = con.execute(
                "SELECT (SELECT COUNT(*) FROM flights), (SELECT COUNT(*) FROM price_snapshots)"
            ).fetchone()
            if not counts or counts[0] == 0 or counts[1] == 0:
                return pd.DataFrame()

            out_clauses = [
                "origin_iata = ?",
                "destination_iata = ?",
                "departure_date >= CAST(? AS DATE)",
                "departure_date <= CAST(? AS DATE)",
            ]
            out_params: list[Any] = [origin, dest, date_from.isoformat(), date_to.isoformat()]

            ret_clauses = [
                "origin_iata = ?",
                "destination_iata = ?",
                "departure_date >= CAST(? AS DATE)",
                "departure_date <= CAST(? AS DATE)",
            ]
            ret_params: list[Any] = [dest, origin, date_from.isoformat(), date_to.isoformat()]

            if upcoming_only:
                now_iso = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
                out_clauses.append("departure_dt >= CAST(? AS TIMESTAMPTZ)")
                out_params.append(now_iso)

            if currency:
                curr = currency.strip().upper()
                out_clauses.append("currency = ?")
                out_params.append(curr)
                ret_clauses.append("currency = ?")
                ret_params.append(curr)

            if allowed_airlines:
                codes = [c.strip().upper() for c in allowed_airlines if c.strip()]
                if codes:
                    placeholders = ", ".join(["?"] * len(codes))
                    out_clauses.append(f"airline IN ({placeholders})")
                    out_params.extend(codes)
                    ret_clauses.append(f"airline IN ({placeholders})")
                    ret_params.extend(codes)

            limit_sql = f"LIMIT {int(limit)}" if limit is not None and limit > 0 else ""

            query = f"""
                WITH snap_ranked AS (
                    SELECT
                        f.id AS flight_id,
                        f.airline,
                        f.flight_number,
                        f.origin_iata,
                        f.destination_iata,
                        CAST(f.departure_dt AS TIMESTAMPTZ) AS departure_dt,
                        CAST(f.arrival_dt AS TIMESTAMPTZ) AS arrival_dt,
                        CAST(SUBSTR(CAST(f.departure_dt AS VARCHAR), 1, 10) AS DATE) AS departure_date,
                        CAST(ps.scraped_at AS TIMESTAMPTZ) AS scraped_at,
                        ps.id AS snapshot_id,
                        ps.hours_before_departure,
                        ps.regular_price,
                        ps.wdc_price,
                        ps.currency,
                        ps.remaining_seats,
                        ps.source_provider,
                        MAX(CAST(ps.scraped_at AS TIMESTAMPTZ)) OVER (
                            PARTITION BY f.id
                        ) AS max_scraped_at
                    FROM flights f
                    JOIN price_snapshots ps ON ps.flight_id = f.id
                ),
                latest AS (
                    SELECT
                        *,
                        ROW_NUMBER() OVER (
                            PARTITION BY flight_id
                            ORDER BY
                                CASE
                                    WHEN source_provider IN ({_LIVE_PROVIDERS_SQL})
                                     AND DATEDIFF('second', scraped_at, max_scraped_at) <= {LIVE_PREFERENCE_WINDOW_HOURS * 3600}
                                    THEN 1
                                    ELSE 0
                                END DESC,
                                scraped_at DESC,
                                snapshot_id DESC
                        ) AS rn
                    FROM snap_ranked
                ),
                cur AS (
                    SELECT * FROM latest WHERE rn = 1
                ),
                outbound AS (
                    SELECT * FROM cur
                    WHERE {" AND ".join(out_clauses)}
                ),
                inbound AS (
                    SELECT * FROM cur
                    WHERE {" AND ".join(ret_clauses)}
                )
                SELECT
                    o.flight_id AS outbound_flight_id,
                    o.airline AS outbound_airline,
                    o.flight_number AS outbound_flight_number,
                    o.origin_iata,
                    o.destination_iata,
                    o.departure_dt AS outbound_departure_dt,
                    o.arrival_dt AS outbound_arrival_dt,
                    o.departure_date AS outbound_date,
                    o.regular_price AS outbound_price,
                    o.wdc_price AS outbound_wdc_price,
                    o.remaining_seats AS outbound_remaining_seats,
                    o.source_provider AS outbound_source_provider,
                    o.hours_before_departure AS outbound_hbd,
                    r.flight_id AS return_flight_id,
                    r.airline AS return_airline,
                    r.flight_number AS return_flight_number,
                    r.departure_dt AS return_departure_dt,
                    r.arrival_dt AS return_arrival_dt,
                    r.departure_date AS return_date,
                    r.regular_price AS return_price,
                    r.wdc_price AS return_wdc_price,
                    r.remaining_seats AS return_remaining_seats,
                    r.source_provider AS return_source_provider,
                    o.currency AS currency,
                    CAST(DATEDIFF('day', o.departure_date, r.departure_date) AS INTEGER) AS stay_days,
                    ROUND(DATEDIFF('minute', o.arrival_dt, r.departure_dt) / 60.0, 1) AS stay_hours,
                    ROUND(o.regular_price + r.regular_price, 2) AS total_price,
                    CASE
                        WHEN o.wdc_price IS NOT NULL AND r.wdc_price IS NOT NULL
                        THEN ROUND(o.wdc_price + r.wdc_price, 2)
                        ELSE NULL
                    END AS total_wdc_price,
                    ROUND(
                        (o.regular_price + r.regular_price)
                        / GREATEST(
                            CAST(DATEDIFF('day', o.departure_date, r.departure_date) AS DOUBLE),
                            1.0
                        ),
                        2
                    ) AS price_per_day
                FROM outbound o
                JOIN inbound r
                  ON r.currency = o.currency
                 AND r.departure_dt > o.arrival_dt
                 AND DATEDIFF('day', o.departure_date, r.departure_date) BETWEEN ? AND ?
                ORDER BY total_price ASC, stay_days ASC, o.departure_dt ASC
                {limit_sql}
            """
            params = [*out_params, *ret_params, int(min_stay_days), int(max_stay_days)]
            return con.execute(query, params).df()

    def get_round_trip_price_matrix(
        self,
        origin_iata: str,
        destination_iata: str,
        date_from: date,
        date_to: date,
        min_stay_days: int,
        max_stay_days: int,
        currency: str | None = None,
        allowed_airlines: list[str] | None = None,
        upcoming_only: bool = True,
    ) -> pd.DataFrame:
        """Return cheapest round-trip price per (outbound_date, return_date) cell for heatmaps."""
        df = self.find_round_trip_options(
            origin_iata=origin_iata,
            destination_iata=destination_iata,
            date_from=date_from,
            date_to=date_to,
            min_stay_days=min_stay_days,
            max_stay_days=max_stay_days,
            currency=currency,
            allowed_airlines=allowed_airlines,
            upcoming_only=upcoming_only,
        )
        if df.empty:
            return pd.DataFrame()

        best_per_cell = (
            df.sort_values(["total_price", "outbound_departure_dt"])
            .drop_duplicates(subset=["outbound_date", "return_date"], keep="first")
            .copy()
        )
        return best_per_cell[
            [
                "outbound_date",
                "return_date",
                "stay_days",
                "total_price",
                "outbound_price",
                "return_price",
                "outbound_flight_number",
                "return_flight_number",
                "currency",
            ]
        ].reset_index(drop=True)

    def get_round_trip_pair_history(
        self,
        outbound_flight_id: int,
        return_flight_id: int,
    ) -> pd.DataFrame:
        """Reconstruct combined outbound + return price trajectory across observation timestamps."""
        out_hist = self.get_flight_history(outbound_flight_id)
        ret_hist = self.get_flight_history(return_flight_id)
        if out_hist.empty or ret_hist.empty:
            return pd.DataFrame()

        out_df = out_hist[["scraped_at", "regular_price", "wdc_price", "currency"]].copy()
        out_df["scraped_at"] = pd.to_datetime(out_df["scraped_at"], utc=True)
        out_df = out_df.rename(
            columns={"regular_price": "outbound_price", "wdc_price": "outbound_wdc_price"}
        )

        ret_df = ret_hist[["scraped_at", "regular_price", "wdc_price"]].copy()
        ret_df["scraped_at"] = pd.to_datetime(ret_df["scraped_at"], utc=True)
        ret_df = ret_df.rename(
            columns={"regular_price": "return_price", "wdc_price": "return_wdc_price"}
        )

        merged = (
            pd.merge(out_df, ret_df, on="scraped_at", how="outer")
            .sort_values("scraped_at")
            .reset_index(drop=True)
        )
        merged["outbound_price"] = merged["outbound_price"].ffill()
        merged["return_price"] = merged["return_price"].ffill()
        merged["outbound_wdc_price"] = merged["outbound_wdc_price"].ffill()
        merged["return_wdc_price"] = merged["return_wdc_price"].ffill()
        merged["currency"] = merged["currency"].ffill().bfill()

        merged = merged.dropna(subset=["outbound_price", "return_price"]).copy()
        if merged.empty:
            return pd.DataFrame()

        merged["total_price"] = (merged["outbound_price"] + merged["return_price"]).round(2)
        both_wdc = merged["outbound_wdc_price"].notna() & merged["return_wdc_price"].notna()
        merged["total_wdc_price"] = pd.NA
        merged.loc[both_wdc, "total_wdc_price"] = (
            merged.loc[both_wdc, "outbound_wdc_price"] + merged.loc[both_wdc, "return_wdc_price"]
        ).round(2)
        return merged.reset_index(drop=True)

    def get_bidirectional_corridors(self) -> pd.DataFrame:
        """Discover all (origin, destination, currency) pairs that have flights in both directions."""
        with self._duck_conn() as con:
            counts = con.execute(
                "SELECT (SELECT COUNT(*) FROM flights), (SELECT COUNT(*) FROM price_snapshots)"
            ).fetchone()
            if not counts or counts[0] == 0 or counts[1] == 0:
                return pd.DataFrame()

            query = """
                WITH per_dir AS (
                    SELECT
                        f.origin_iata,
                        f.destination_iata,
                        ps.currency,
                        COUNT(DISTINCT f.id) AS flight_count,
                        MIN(CAST(SUBSTR(CAST(f.departure_dt AS VARCHAR), 1, 10) AS DATE)) AS min_date,
                        MAX(CAST(SUBSTR(CAST(f.departure_dt AS VARCHAR), 1, 10) AS DATE)) AS max_date
                    FROM flights f
                    JOIN price_snapshots ps ON ps.flight_id = f.id
                    GROUP BY f.origin_iata, f.destination_iata, ps.currency
                )
                SELECT
                    o.origin_iata,
                    o.destination_iata,
                    o.currency,
                    o.flight_count AS outbound_flights,
                    r.flight_count AS return_flights,
                    LEAST(o.min_date, r.min_date) AS min_date,
                    GREATEST(o.max_date, r.max_date) AS max_date
                FROM per_dir o
                JOIN per_dir r
                  ON o.origin_iata = r.destination_iata
                 AND o.destination_iata = r.origin_iata
                 AND o.currency = r.currency
                ORDER BY (o.flight_count + r.flight_count) DESC, o.origin_iata, o.destination_iata
            """
            return con.execute(query).df()

    def get_round_trip_leg_coverage(
        self,
        origin_iata: str,
        destination_iata: str,
        date_from: date,
        date_to: date,
        currency: str | None = None,
        allowed_airlines: list[str] | None = None,
    ) -> dict[str, Any]:
        """Summarize collected outbound and return flight counts and date spans in a period."""
        origin = origin_iata.strip().upper()
        dest = destination_iata.strip().upper()
        empty = {
            "outbound_count": 0,
            "outbound_min_date": None,
            "outbound_max_date": None,
            "return_count": 0,
            "return_min_date": None,
            "return_max_date": None,
        }
        with self._duck_conn() as con:
            counts = con.execute(
                "SELECT (SELECT COUNT(*) FROM flights), (SELECT COUNT(*) FROM price_snapshots)"
            ).fetchone()
            if not counts or counts[0] == 0 or counts[1] == 0:
                return empty

            extra_clauses: list[str] = []
            extra_params: list[Any] = []
            if currency:
                extra_clauses.append("ps.currency = ?")
                extra_params.append(currency.strip().upper())
            if allowed_airlines:
                codes = [c.strip().upper() for c in allowed_airlines if c.strip()]
                if codes:
                    placeholders = ", ".join(["?"] * len(codes))
                    extra_clauses.append(f"f.airline IN ({placeholders})")
                    extra_params.extend(codes)
            extra_sql = f" AND {' AND '.join(extra_clauses)}" if extra_clauses else ""

            query = f"""
                SELECT
                    COUNT(DISTINCT f.id) AS cnt,
                    MIN(CAST(SUBSTR(CAST(f.departure_dt AS VARCHAR), 1, 10) AS DATE)) AS min_d,
                    MAX(CAST(SUBSTR(CAST(f.departure_dt AS VARCHAR), 1, 10) AS DATE)) AS max_d
                FROM flights f
                JOIN price_snapshots ps ON ps.flight_id = f.id
                WHERE f.origin_iata = ?
                  AND f.destination_iata = ?
                  AND CAST(SUBSTR(CAST(f.departure_dt AS VARCHAR), 1, 10) AS DATE) >= CAST(? AS DATE)
                  AND CAST(SUBSTR(CAST(f.departure_dt AS VARCHAR), 1, 10) AS DATE) <= CAST(? AS DATE)
                  {extra_sql}
            """
            out_row = con.execute(
                query,
                [origin, dest, date_from.isoformat(), date_to.isoformat(), *extra_params],
            ).fetchone()
            ret_row = con.execute(
                query,
                [dest, origin, date_from.isoformat(), date_to.isoformat(), *extra_params],
            ).fetchone()

        return {
            "outbound_count": int(out_row[0]) if out_row and out_row[0] else 0,
            "outbound_min_date": pd.to_datetime(out_row[1]).date() if out_row and out_row[1] is not None else None,
            "outbound_max_date": pd.to_datetime(out_row[2]).date() if out_row and out_row[2] is not None else None,
            "return_count": int(ret_row[0]) if ret_row and ret_row[0] else 0,
            "return_min_date": pd.to_datetime(ret_row[1]).date() if ret_row and ret_row[1] is not None else None,
            "return_max_date": pd.to_datetime(ret_row[2]).date() if ret_row and ret_row[2] is not None else None,
        }

