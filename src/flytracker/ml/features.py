"""Feature engineering for flight price trajectories and seasonality."""

from __future__ import annotations

import hashlib
from datetime import date, timedelta

import holidays
import numpy as np
import pandas as pd

# Major European & Wizz Air airport IATA -> ISO country code mapping for holiday features
_AIRPORT_COUNTRY_MAP: dict[str, str] = {
    # Poland
    "WAW": "PL", "WMI": "PL", "KRK": "PL", "KTW": "PL", "GDN": "PL", "WRO": "PL", "POZ": "PL", "RZE": "PL",
    # United Kingdom
    "LTN": "GB", "LGW": "GB", "STN": "GB", "LHR": "GB", "MAN": "GB", "BHX": "GB", "EDI": "GB", "BRS": "GB",
    # Italy
    "FCO": "IT", "CIA": "IT", "MXP": "IT", "BGY": "IT", "NAP": "IT", "VCE": "IT", "BLQ": "IT", "CTA": "IT",
    # Spain
    "BCN": "ES", "MAD": "ES", "AGP": "ES", "ALC": "ES", "PMI": "ES", "TFS": "ES", "VLC": "ES",
    # Hungary / Central Europe
    "BUD": "HU", "VIE": "AT", "PRG": "CZ", "BTS": "SK", "OTP": "RO", "SOF": "BG",
    # Germany / France / Benelux / Nordics
    "BER": "DE", "DTM": "DE", "HHN": "DE", "CGN": "DE", "BVA": "FR", "ORY": "FR", "NCE": "FR",
    "EIN": "NL", "CRL": "BE", "TRF": "NO", "NYO": "SE", "CPH": "DK", "KEF": "IS",
    # Mediterranean & Middle East
    "ATH": "GR", "SKG": "GR", "LCA": "CY", "MLA": "MT", "TLV": "IL", "AUH": "AE", "DXB": "AE",
}

FEATURE_COLUMNS: list[str] = [
    "days_before_departure",
    "departure_dow",
    "departure_hour",
    "is_weekend_flight",
    "scrape_dow",
    "scrape_hour",
    "is_holiday_window",
    "regular_price",
    "pct_change_prev",
    "pct_above_flight_min",
    "route_price_zscore",
    "rolling_avg_7obs",
    "rolling_std_7obs",
    "remaining_seats_filled",
    "has_seat_info",
    "is_promo_active",
    "flight_obs_count",
    "route_hash",
]


def _route_hash(origin: str, dest: str, currency: str) -> int:
    digest = hashlib.md5(f"{origin}:{dest}:{currency}".encode()).hexdigest()
    return int(digest[:6], 16) % 10_000


def _is_near_holiday(dep_date: date, origin: str, dest: str, window_days: int = 2) -> int:
    years = {dep_date.year, (dep_date - timedelta(days=window_days)).year, (dep_date + timedelta(days=window_days)).year}
    countries = {
        _AIRPORT_COUNTRY_MAP.get(origin.upper(), "PL"),
        _AIRPORT_COUNTRY_MAP.get(dest.upper(), "GB"),
    }
    for country in countries:
        try:
            cal = holidays.country_holidays(country, years=list(years))
        except NotImplementedError:
            continue
        for delta in range(-window_days, window_days + 1):
            if (dep_date + timedelta(days=delta)) in cal:
                return 1
    return 0


def build_feature_matrix(enriched_df: pd.DataFrame) -> pd.DataFrame:
    """Transform DuckDB enriched snapshot dataframe into ML-ready feature matrix."""
    if enriched_df.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    df = enriched_df.copy()
    dep_dt = pd.to_datetime(df["departure_dt"], utc=True)
    scraped_dt = pd.to_datetime(df["scraped_at"], utc=True)

    df["departure_dow"] = dep_dt.dt.day_of_week.astype(float)
    df["departure_hour"] = dep_dt.dt.hour.astype(float)
    df["is_weekend_flight"] = dep_dt.dt.day_of_week.isin([4, 5, 6]).astype(float)
    df["scrape_dow"] = scraped_dt.dt.day_of_week.astype(float)
    df["scrape_hour"] = scraped_dt.dt.hour.astype(float)

    df["is_holiday_window"] = [
        float(_is_near_holiday(d.date(), str(o), str(dst)))
        for d, o, dst in zip(dep_dt, df["origin_iata"], df["destination_iata"])
    ]

    df["pct_change_prev"] = df["pct_change_prev"].fillna(0.0).astype(float)
    df["pct_above_flight_min"] = df["pct_above_flight_min"].fillna(0.0).astype(float)
    df["route_price_zscore"] = df["route_price_zscore"].fillna(0.0).astype(float)
    df["rolling_avg_7obs"] = df["rolling_avg_7obs"].fillna(df["regular_price"]).astype(float)
    df["rolling_std_7obs"] = df["rolling_std_7obs"].fillna(0.0).astype(float)

    seats_series = pd.to_numeric(df["remaining_seats"], errors="coerce")
    df["has_seat_info"] = seats_series.notna().astype(float)
    df["remaining_seats_filled"] = seats_series.fillna(-1.0).astype(float)

    df["is_promo_active"] = pd.to_numeric(df["is_promo_active"], errors="coerce").fillna(0.0).astype(float)
    df["flight_obs_count"] = pd.to_numeric(df["flight_obs_count"], errors="coerce").fillna(1.0).astype(float)
    df["route_hash"] = [
        float(_route_hash(str(o), str(dst), str(curr)))
        for o, dst, curr in zip(df["origin_iata"], df["destination_iata"], df["currency"])
    ]

    # Replace any inf values safely
    features = df[FEATURE_COLUMNS].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return features
