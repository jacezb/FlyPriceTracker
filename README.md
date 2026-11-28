# FlyPriceTracker

Hybrid **Modal.com (24/7 serverless cloud)** + **Personal PC (on-demand dashboard, live Google Flights scraping & ML training)** flight price intelligence tracker built for **Wizz Air** (`W6`, `W4`, `W9`) and configurable flight APIs. Supports both **one-way** and **bidirectional round-trip** monitoring with flexible journey-length ranges and automated best-option detection.

---

## Architecture Overview

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Modal.com Serverless (24/7)                                             │
│ • Scheduled collector every 30 min (adaptive jitter -> <0.5s no-ops)    │
│ • Official Travelpayouts API (cached monthly fares, zero anti-bot)      │
│ • Single-writer SQLite on NVMe /tmp + atomic .backup() -> Modal Volume  │
│ • Round-trip & one-way BUY_NOW alerts via Apprise (12h cooldown)        │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Bidirectional merge sync (pull + push)
                                │ (never overwrites local scrapes)
┌───────────────────────────────▼─────────────────────────────────────────┐
│ Personal PC (On-Demand)                                                 │
│ • Local live scraping via fast_flights (Google Flights, real flight #s, │
│   airport TZ -> UTC normalization, gentle pacing & partial-save)        │
│ • SQLite (WAL) + DuckDB OLAP analytics (24h live-provider precedence)   │
│ • Cold-Start Heuristics + LightGBM Quantile Regression (P10 / P50 / P90)│
│ • Streamlit + Plotly dashboard (Best round trips, matrix, 3-step wizard)│
└─────────────────────────────────────────────────────────────────────────┘
```

### Key Capabilities

- **Round-Trip Tracking & Best Journey Detection:**
  - Configure a route as **Round-trip** with a travel window (`date_from..date_to`) and journey duration range (`min_stay_days..max_stay_days`). The whole journey fits inside `[date_from, date_to]`, so outbound scraping automatically spans `[date_from, date_to - min_stay_days]` and return scraping spans `[date_from + min_stay_days, date_to]`.
  - DuckDB pairs every valid `(outbound, return)` combination matching currency, stay range (calendar days), and physical arrival-before-departure validity, ranking the best total fares and computing combined `BUY_NOW` / `WATCH` / `WAIT` signals.
- **Hybrid Multi-Provider Acquisition (`DEFAULT_PROVIDER` & `ENABLE_DIRECT_SCRAPING`):**
  - `travelpayouts` *(default — free official REST API)*: **Travelpayouts / Aviasales Data API v3** (`limit=1000`, 1 call per month per leg, zero anti-bot friction on Modal Cloud).
  - `fast_flights` *(recommended for on-demand local live schedules)*: Free **Google Flights** Protobuf/`primp` fetcher with a null-safe `ds:1` parser, real carrier flight number extraction (e.g. `W61495`), offline IATA → IANA UTC timezone normalization (`airports_tz.py`), gentle pacing (`concurrency=2`, retry + partial-save), and 1-click triggering from the Streamlit sidebar.
  - `serpapi`: Official **SerpApi Google Flights REST API** (250 free live searches/month, works on Modal Cloud).
  - `kiwi`: Official **Kiwi.com Tequila REST API** (for existing Tequila key holders).
  - **Optional Direct Scraping (`ENABLE_DIRECT_SCRAPING=true`, off by default):** Unlocks `wizz_direct` (Playwright), `wizz_llm_mcp` (semi-automatic local LiteLLM + `@playwright/mcp` agent with Pause/Resume), `hybrid`, and the **Local Wizz Air scrape** UI tab. When `false`, all direct scraping providers and UI controls are hidden.
- **Unified Cross-Provider Flight Identity & 24h Live Precedence:**
  - `fast_flights` and `travelpayouts` map onto the same `flights` record (`airline`, `flight_number`, UTC `departure_dt`) so trajectories merge cleanly without duplicate options.
  - Queries automatically prefer live providers (`fast_flights`, `serpapi`, `wizz_direct`, `wizz_llm_mcp`, `kiwi`) over cached `travelpayouts` whenever a live snapshot exists within 24 hours of a flight's newest observation.
- **Non-Destructive Bidirectional Modal Sync:**
  - `FlightRepository.merge_from()` merges routes, flights (remapping IDs), snapshots, and alerts idempotently in both directions (`Modal -> Local` and `Local -> Modal` via `merge_db_remote`), preserving locally scraped `fast_flights` data on `--sync` and UI syncs.
  - Automatic schema migrations (`ALTER TABLE`) upgrade existing local and Modal Volume SQLite databases seamlessly.
- **ML Price Predictor & Alerts:**
  - **Cold-start heuristics** from Day 1 (target price hits, seat scarcity, route P15 floor, last-minute window) seamlessly upgrading to **LightGBM Quantile Regression (`P10 / P50 / P90`)** once ≥40 multi-observation snapshots accumulate.
  - **Apprise** notifications (Telegram, Discord, Email, etc.) with separate 12h cooldown tracking for one-way (`alert_history`) and round-trip (`round_trip_alert_history`) deals (re-alerting early if price drops >5% further).

---

## Dashboard Overview (Streamlit + Plotly)

- **Best round trips**: Ranked round-trip combinations for tracked routes or ad-hoc corridors, interactive stay-length slider, collected flight date-coverage indicator, compact **Outbound date × Stay length** (or **Outbound × Return date**) tile price matrix with `★` cheapest-option highlight, and combined historical price trajectory chart.
- **Buy / wait signals**: Per-flight `BUY_NOW` / `WATCH` / `WAIT` recommendations with LightGBM `P10 / P50` floors or heuristic rationale.
- **Trajectories & curves**: Single-flight price history and 2D booking curves (price vs. days before departure).
- **Tracked routes**: Clean route list with inline **Edit**, **Pause/Resume**, and confirmed **Delete** actions, a **3-step guided wizard** (`1. Route & trip` → `2. Dates & stay` → `3. Target & save`) for adding/editing routes, and a collapsible **Danger zone · Reset database** section (local + optional Modal Cloud).
- **Providers**: Snapshot coverage and average fare breakdown by provider.
- **Sidebar controls**: **Two-way sync with Modal**, **Trigger remote cloud scrape**, **Fetch live flights (`fast_flights`)** with optional **Auto-push to Modal after scrape**, and local **Train quantile predictor** (with optional upload to Modal).

---

## Quickstart (Local PC)

```bash
# 1. Install dependencies (Streamlit UI + dev tools)
uv sync --extra local-ui --extra dev

# 2. Configure environment variables
cp .env.example .env
# Edit .env and set TRAVELPAYOUTS_API_TOKEN (free), optional SERPAPI_API_KEY, ALERT_URLS, etc.

# 3. Explore immediately with synthetic round-trip demo data (WAW <-> LTN, 3-7d)
uv run --no-sync flytracker seed-demo
uv run --no-sync flytracker trips
uv run --no-sync flytracker train
uv run --no-sync flytracker predict
uv run --no-sync flytracker ui
```

*(Optional extras: add `--extra browser` and `uv run playwright install chromium` for `wizz_direct`, and `--extra llm-mcp` for `wizz_llm_mcp` when `ENABLE_DIRECT_SCRAPING=true`.)*

---

## CLI Reference

```bash
# Add or update a round-trip route (whole journey fits inside date_from..date_to)
uv run --no-sync flytracker route add WAW TFS 2027-01-04 2027-02-20 \
  --round-trip --min-days 7 --max-days 10 --airline WIZZ --currency PLN --target 650 --push-modal

# Add a one-way route
uv run --no-sync flytracker route add WAW LTN 2027-01-10 2027-01-25 --target 180

# List configured routes
uv run --no-sync flytracker route list

# Run a local scrape (default provider or override) and optionally push-merge to Modal
uv run --no-sync flytracker scrape --force
uv run --no-sync flytracker scrape --force --provider fast_flights --push-modal

# Inspect ranked best round-trip options (tracked routes or ad-hoc period)
uv run --no-sync flytracker trips
uv run --no-sync flytracker trips --origin WAW --dest TFS --from 2027-01-04 --to 2027-02-20 --min-days 7 --max-days 10

# Single-leg Buy/Wait signals & LightGBM training
uv run --no-sync flytracker predict
uv run --no-sync flytracker train --push-modal

# Modal Cloud sync commands (all merges preserve local scrapes)
uv run --no-sync flytracker sync pull-db          # Modal -> Local merge (add --overwrite to replace)
uv run --no-sync flytracker sync push-db          # Local -> Modal merge
uv run --no-sync flytracker sync both             # Full bidirectional merge sync
uv run --no-sync flytracker sync remote-scrape    # Trigger cloud collector immediately

# Launch local dashboard (add --sync to merge Modal DB before starting)
uv run --no-sync flytracker ui
uv run --no-sync flytracker ui --sync
```

---

## Deploying 24/7 to Modal.com

```bash
# 1. Authenticate Modal CLI
uv run --no-sync modal token new

# 2. Create or refresh your Modal Secret from .env
uv run --no-sync modal secret create flytracker-secrets --from-dotenv .env --force

# 3. Deploy the 24/7 serverless collector and single-writer RPCs
uv run --no-sync flytracker deploy

# 4. Sync routes/data anytime between PC and Modal Cloud
uv run --no-sync flytracker sync both
```

---

## Project Structure

```text
src/flytracker/
├── config.py                  # Pydantic v2 settings & provider gating
├── cli.py                     # Typer + Rich CLI (`route`, `scrape`, `trips`, `train`, `sync`, `ui`)
├── alerts/notifier.py         # Apprise notifications (one-way & round-trip)
├── cloud/
│   ├── modal_app.py           # Modal 24/7 scheduled collector & single-writer Volume RPCs
│   ├── runner.py              # Shared scrape -> store -> evaluate -> alert cycle
│   └── scheduler.py           # Adaptive pre-computed jitter (`next_scrape_at`)
├── db/
│   ├── analytics.py           # DuckDB OLAP windows, round-trip pairing/matrix/history, 24h live preference
│   └── repository.py          # SQLite WAL repo, schema migration, atomic backup, idempotent merge & reset
├── ml/
│   ├── features.py            # Calendar & holiday feature engineering
│   ├── heuristics.py          # Cold-start statistical Buy/Watch/Wait rules
│   ├── predictor.py           # LightGBM Quantile Regression (P10 / P50 / P90)
│   └── round_trip.py          # Combined round-trip scoring & ranking
├── models/
│   ├── domain.py              # RouteConfig (`TripType`, `scrape_legs`), FlightQuote, RoundTripOption
│   ├── schema.py              # Embedded SQLite schema for wheel & Modal portability
│   └── db_schema.sql          # Reference SQLite DDL
├── providers/
│   ├── airports_tz.py         # Offline IATA -> IANA timezone UTC converter
│   ├── base.py                # Provider protocol, factory & direct-scraping guard
│   ├── travelpayouts.py       # Official Travelpayouts Data API v3 (`limit=1000`)
│   ├── fast_flights_provider.py # Live Google Flights (`ds:1` safe parser, real flight #s, gentle pacing)
│   ├── serpapi_flights.py     # Official SerpApi Google Flights REST API
│   ├── kiwi_tequila.py        # Official Kiwi Tequila REST API
│   ├── wizzair_direct.py      # Optional Playwright Wizz Air scraper (`ENABLE_DIRECT_SCRAPING=true`)
│   ├── wizzair_mcp_llm.py     # Optional local LiteLLM + @playwright/mcp agent (`ENABLE_DIRECT_SCRAPING=true`)
│   └── hybrid.py              # Optional API + direct deep-check hybrid provider
├── sync/modal_sync.py         # Modal Volume/RPC client (pull-merge, push-merge, two-way sync, route CRUD)
└── ui/app.py                  # Streamlit + Plotly dashboard

tests/                         # 46 unit, integration, CLI & headless Streamlit AppTest tests
```

## Running Tests & Linting

```bash
uv run --no-sync ruff check src tests
uv run --no-sync pytest -v
```
