"""SQLite WAL schema definition embedded as Python constant for Modal & wheel portability."""

SCHEMA_SQL = """
-- FlyPriceTracker SQLite Schema (WAL Mode)

CREATE TABLE IF NOT EXISTS tracked_routes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    airline TEXT NOT NULL DEFAULT 'WIZZ',
    origin_iata TEXT NOT NULL,
    destination_iata TEXT NOT NULL,
    date_from TEXT NOT NULL,
    date_to TEXT NOT NULL,
    currency TEXT NOT NULL DEFAULT 'PLN',
    provider_override TEXT,
    target_max_price REAL,
    trip_type TEXT NOT NULL DEFAULT 'one_way',
    min_stay_days INTEGER,
    max_stay_days INTEGER,
    is_active INTEGER NOT NULL DEFAULT 1,
    last_scraped_at TEXT,
    next_scrape_at TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    UNIQUE(airline, origin_iata, destination_iata, date_from, date_to)
);

CREATE TABLE IF NOT EXISTS flights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    airline TEXT NOT NULL,
    flight_number TEXT NOT NULL,
    origin_iata TEXT NOT NULL,
    destination_iata TEXT NOT NULL,
    departure_dt TEXT NOT NULL,
    arrival_dt TEXT NOT NULL,
    UNIQUE(airline, flight_number, departure_dt)
);

CREATE TABLE IF NOT EXISTS price_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    flight_id INTEGER NOT NULL REFERENCES flights(id) ON DELETE CASCADE,
    scraped_at TEXT NOT NULL,
    hours_before_departure REAL NOT NULL,
    regular_price REAL NOT NULL,
    wdc_price REAL,
    currency TEXT NOT NULL,
    remaining_seats INTEGER,
    fare_class TEXT,
    is_promo_active INTEGER NOT NULL DEFAULT 0,
    source_provider TEXT NOT NULL DEFAULT 'fast_flights'
);

CREATE TABLE IF NOT EXISTS alert_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    flight_id INTEGER NOT NULL REFERENCES flights(id) ON DELETE CASCADE,
    sent_at TEXT NOT NULL,
    action TEXT NOT NULL,
    triggered_price REAL NOT NULL,
    currency TEXT NOT NULL,
    reason TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS round_trip_alert_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    route_id INTEGER REFERENCES tracked_routes(id) ON DELETE CASCADE,
    outbound_flight_id INTEGER NOT NULL REFERENCES flights(id) ON DELETE CASCADE,
    return_flight_id INTEGER NOT NULL REFERENCES flights(id) ON DELETE CASCADE,
    sent_at TEXT NOT NULL,
    action TEXT NOT NULL,
    triggered_price REAL NOT NULL,
    currency TEXT NOT NULL,
    reason TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_routes_due
    ON tracked_routes(is_active, next_scrape_at);

CREATE INDEX IF NOT EXISTS idx_flights_route_dep
    ON flights(origin_iata, destination_iata, departure_dt);

CREATE INDEX IF NOT EXISTS idx_snapshots_flight_time
    ON price_snapshots(flight_id, scraped_at);

CREATE INDEX IF NOT EXISTS idx_snapshots_hbd
    ON price_snapshots(hours_before_departure);

CREATE INDEX IF NOT EXISTS idx_snapshots_provider
    ON price_snapshots(source_provider);

CREATE INDEX IF NOT EXISTS idx_alerts_flight_time
    ON alert_history(flight_id, sent_at);

CREATE INDEX IF NOT EXISTS idx_rt_alerts_pair_time
    ON round_trip_alert_history(outbound_flight_id, return_flight_id, sent_at);
"""
