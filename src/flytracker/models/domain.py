"""Pydantic v2 domain models for FlyPriceTracker."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator

from flytracker.config import ProviderMode


def utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class SignalAction(str, Enum):
    """Actionable ticket-buying recommendation."""

    BUY_NOW = "BUY_NOW"
    WATCH = "WATCH"
    WAIT = "WAIT"


class TripType(str, Enum):
    """Whether a tracked route monitors one-way or bidirectional round-trip flights."""

    ONE_WAY = "one_way"
    ROUND_TRIP = "round_trip"


class RouteConfig(BaseModel):
    """A monitored flight route and date range (one-way or round-trip)."""

    id: int | None = None
    airline: str = Field(default="WIZZ", description="Logical airline group or IATA code")
    origin_iata: str = Field(min_length=3, max_length=3)
    destination_iata: str = Field(min_length=3, max_length=3)
    date_from: date
    date_to: date
    currency: str = Field(default="PLN", min_length=3, max_length=3)
    provider_override: ProviderMode | None = Field(
        default=None,
        description="Optional per-route provider mode override",
    )
    target_max_price: float | None = Field(default=None, gt=0)
    trip_type: TripType = Field(default=TripType.ONE_WAY)
    min_stay_days: int | None = Field(default=None, ge=0, le=365)
    max_stay_days: int | None = Field(default=None, ge=0, le=365)
    is_active: bool = True
    last_scraped_at: datetime | None = None
    next_scrape_at: datetime | None = None
    created_at: datetime | None = None

    @field_validator("origin_iata", "destination_iata", "currency", "airline")
    @classmethod
    def _upper_code(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("date_to")
    @classmethod
    def _validate_date_range(cls, value: date, info) -> date:
        date_from = info.data.get("date_from")
        if date_from and value < date_from:
            raise ValueError("date_to must be on or after date_from")
        return value

    @model_validator(mode="after")
    def _validate_trip_configuration(self) -> RouteConfig:
        if self.trip_type == TripType.ROUND_TRIP:
            if self.min_stay_days is None and self.max_stay_days is None:
                raise ValueError(
                    "Round-trip routes require min_stay_days and max_stay_days"
                )
            if self.min_stay_days is None:
                self.min_stay_days = self.max_stay_days
            if self.max_stay_days is None:
                self.max_stay_days = self.min_stay_days
            assert self.min_stay_days is not None and self.max_stay_days is not None
            if self.max_stay_days < self.min_stay_days:
                raise ValueError("max_stay_days must be on or above min_stay_days")
            window_days = (self.date_to - self.date_from).days
            if window_days < self.min_stay_days:
                raise ValueError(
                    f"Date range ({window_days} days) is shorter than min_stay_days "
                    f"({self.min_stay_days} days); the whole journey must fit within date_from..date_to"
                )
        else:
            if self.min_stay_days is not None or self.max_stay_days is not None:
                raise ValueError(
                    "min_stay_days and max_stay_days are only valid when trip_type is 'round_trip'"
                )
        return self

    @property
    def is_round_trip(self) -> bool:
        """Return True when this route tracks both outbound and return legs."""
        return self.trip_type == TripType.ROUND_TRIP

    @property
    def route_label(self) -> str:
        """Human-readable route corridor label."""
        arrow = "<->" if self.is_round_trip else "->"
        return f"{self.origin_iata} {arrow} {self.destination_iata}"

    @property
    def stay_range_label(self) -> str:
        """Compact stay duration description (e.g. '7-10d' or '7d')."""
        if not self.is_round_trip or self.min_stay_days is None or self.max_stay_days is None:
            return "-"
        if self.min_stay_days == self.max_stay_days:
            return f"{self.min_stay_days}d"
        return f"{self.min_stay_days}-{self.max_stay_days}d"

    def scrape_legs(self) -> list[RouteConfig]:
        """Expand into one or two one-way legs covering valid outbound and return dates.

        For round-trip routes, the whole journey fits within `[date_from, date_to]`, so:
        - Outbound leg covers `[date_from, date_to - min_stay_days]`
        - Return leg covers `[date_from + min_stay_days, date_to]`
        """
        if not self.is_round_trip:
            return [self]
        assert self.min_stay_days is not None
        outbound = RouteConfig(
            airline=self.airline,
            origin_iata=self.origin_iata,
            destination_iata=self.destination_iata,
            date_from=self.date_from,
            date_to=self.date_to - timedelta(days=self.min_stay_days),
            currency=self.currency,
            provider_override=self.provider_override,
            target_max_price=None,
            trip_type=TripType.ONE_WAY,
            is_active=self.is_active,
        )
        inbound = RouteConfig(
            airline=self.airline,
            origin_iata=self.destination_iata,
            destination_iata=self.origin_iata,
            date_from=self.date_from + timedelta(days=self.min_stay_days),
            date_to=self.date_to,
            currency=self.currency,
            provider_override=self.provider_override,
            target_max_price=None,
            trip_type=TripType.ONE_WAY,
            is_active=self.is_active,
        )
        return [outbound, inbound]


class FlightQuote(BaseModel):
    """Normalized flight fare observation produced by any FlightDataProvider."""

    airline: str = Field(description="Operating carrier IATA code, e.g. W6, W4, W9")
    flight_number: str = Field(description="Full flight designator, e.g. W61301")
    origin_iata: str = Field(min_length=3, max_length=3)
    destination_iata: str = Field(min_length=3, max_length=3)
    departure_dt: datetime
    arrival_dt: datetime
    regular_price: float = Field(gt=0)
    wdc_price: float | None = Field(default=None, gt=0)
    currency: str = Field(default="PLN", min_length=3, max_length=3)
    remaining_seats: int | None = Field(default=None, ge=0)
    fare_class: str | None = None
    is_promo_active: bool = False
    source_provider: str = Field(default=ProviderMode.SERPAPI.value)
    scraped_at: datetime = Field(default_factory=utc_now)

    @field_validator("origin_iata", "destination_iata", "currency", "airline", "flight_number")
    @classmethod
    def _normalize_upper(cls, value: str) -> str:
        return value.strip().upper().replace(" ", "")

    @property
    def hours_before_departure(self) -> float:
        """Compute non-negative hours between scrape time and scheduled departure."""
        dep = (
            self.departure_dt
            if self.departure_dt.tzinfo is not None
            else self.departure_dt.replace(tzinfo=UTC)
        )
        scraped = (
            self.scraped_at
            if self.scraped_at.tzinfo is not None
            else self.scraped_at.replace(tzinfo=UTC)
        )
        delta_hours = (dep - scraped).total_seconds() / 3600.0
        return max(0.0, round(delta_hours, 2))


class PriceSnapshot(BaseModel):
    """Stored time-series price snapshot row."""

    id: int
    flight_id: int
    scraped_at: datetime
    hours_before_departure: float
    regular_price: float
    wdc_price: float | None = None
    currency: str
    remaining_seats: int | None = None
    fare_class: str | None = None
    is_promo_active: bool = False
    source_provider: str


class PredictionResult(BaseModel):
    """Buy/Wait recommendation with predicted future minimum price quantiles."""

    flight_id: int
    flight_number: str
    origin_iata: str
    destination_iata: str
    departure_dt: datetime
    current_price: float
    wdc_price: float | None = None
    currency: str
    remaining_seats: int | None = None
    hours_before_departure: float
    predicted_q10: float | None = None
    predicted_q50: float | None = None
    predicted_q90: float | None = None
    action: SignalAction
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    model_source: str = Field(description="'lightgbm' or 'heuristic'")


class RoundTripOption(BaseModel):
    """Evaluated round-trip (outbound + return) ticket option within a period and stay range."""

    route_id: int | None = None
    rank: int = Field(ge=1)
    origin_iata: str = Field(min_length=3, max_length=3)
    destination_iata: str = Field(min_length=3, max_length=3)
    currency: str = Field(min_length=3, max_length=3)

    outbound_flight_id: int
    outbound_airline: str
    outbound_flight_number: str
    outbound_departure_dt: datetime
    outbound_arrival_dt: datetime
    outbound_price: float = Field(gt=0)
    outbound_wdc_price: float | None = Field(default=None, gt=0)
    outbound_remaining_seats: int | None = Field(default=None, ge=0)
    outbound_source_provider: str
    outbound_action: SignalAction | None = None

    return_flight_id: int
    return_airline: str
    return_flight_number: str
    return_departure_dt: datetime
    return_arrival_dt: datetime
    return_price: float = Field(gt=0)
    return_wdc_price: float | None = Field(default=None, gt=0)
    return_remaining_seats: int | None = Field(default=None, ge=0)
    return_source_provider: str
    return_action: SignalAction | None = None

    stay_days: int = Field(ge=0)
    stay_hours: float = Field(ge=0.0)
    total_price: float = Field(gt=0)
    total_wdc_price: float | None = Field(default=None, gt=0)
    price_per_day: float = Field(gt=0)
    hours_before_departure: float = Field(ge=0.0)

    predicted_total_q10: float | None = None
    predicted_total_q50: float | None = None
    predicted_total_q90: float | None = None
    action: SignalAction
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    model_source: str = Field(description="'lightgbm' or 'heuristic'")


class ScrapeRunSummary(BaseModel):
    """Execution telemetry returned by a scrape cycle."""

    routes_checked: int = 0
    quotes_collected: int = 0
    snapshots_inserted: int = 0
    alerts_sent: int = 0
    errors: list[str] = Field(default_factory=list)
    provider_usage: dict[str, int] = Field(default_factory=dict)

