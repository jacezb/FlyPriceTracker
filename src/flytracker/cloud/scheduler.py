"""Adaptive scraping cadence and pre-computed cost-free jitter for Modal."""

from __future__ import annotations

import random
from datetime import datetime, timedelta

from flytracker.models.domain import RouteConfig, utc_now


def compute_next_scrape_at(
    route: RouteConfig,
    now: datetime | None = None,
    rng: random.Random | None = None,
) -> datetime:
    """Compute the next scrape timestamp with adaptive cadence + randomized jitter.

    Pre-computing jitter into `tracked_routes.next_scrape_at` eliminates the need to
    call `time.sleep()` inside billed serverless containers on Modal.com.
    """
    current = now or utc_now()
    generator = rng or random.Random()

    today = current.date()
    nearest_future_date = max(route.date_from, today)
    days_until_departure = max(0, (nearest_future_date - today).days)

    if days_until_departure > 90:
        base_hours = 20.0
        jitter_minutes = 60.0
    elif days_until_departure > 30:
        base_hours = 10.0
        jitter_minutes = 45.0
    elif days_until_departure > 7:
        base_hours = 5.0
        jitter_minutes = 35.0
    else:
        base_hours = 2.5
        jitter_minutes = 20.0

    offset_minutes = generator.uniform(-jitter_minutes, jitter_minutes)
    total_minutes = max(30.0, base_hours * 60.0 + offset_minutes)
    return current + timedelta(minutes=total_minutes)

