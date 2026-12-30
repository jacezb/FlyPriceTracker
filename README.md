<div align="center">

# ✈️ FlyPriceTracker

**24/7 serverless flight price tracker, round-trip deal finder, and ML fare predictor**  
Built for **Wizz Air** (`W6`, `W4`, `W9`) and configurable flight APIs — combining an always-on **Modal.com** collector with an on-demand **Streamlit + DuckDB + LightGBM** workbench on your PC.

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Modal Serverless](https://img.shields.io/badge/Cloud-Modal.com-00D26A?style=for-the-badge)](https://modal.com/)
[![Streamlit + Plotly](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Plotly-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![DuckDB](https://img.shields.io/badge/OLAP-DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![LightGBM](https://img.shields.io/badge/ML-LightGBM%20Quantile-02569B?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![Ruff](https://img.shields.io/badge/Code%20Style-Ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Tests](https://img.shields.io/badge/Tests-pytest%20(48%20cases)-2EA44F?style=for-the-badge&logo=pytest&logoColor=white)](#development--testing)

<p>
  <a href="#why-flypricetracker">Highlights</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#data-providers">Providers</a> •
  <a href="#how-buy--watch--wait-signals-work">ML Signals</a> •
  <a href="#dashboard-tour">Dashboard</a> •
  <a href="#quickstart-local-pc">Quickstart</a> •
  <a href="#deploying-247-to-modalcom">Modal Cloud</a> •
  <a href="#cli-reference">CLI</a>
</p>

</div>

---

## Why FlyPriceTracker?

Most flight trackers either run fragile scrapers on your laptop or lock your price history inside a third-party app. **FlyPriceTracker** splits the workload cleanly between cheap serverless cloud collection and rich local analytics:

- **☁️ 24/7 Cloud + 💻 Local Workbench:** Modal.com handles scheduled fare collection and instant alerts around the clock; your PC runs the interactive dashboard, live Google Flights lookups, and LightGBM model training whenever you want.
- **🔄 Non-Destructive Bidirectional Sync:** `FlightRepository.merge_from()` merges routes, flights (remapping IDs), snapshots, and alerts idempotently in both directions (`Modal ↔ Local`) — local scrapes are never overwritten.
- **🔁 Smart Round-Trip Pairing:** Configure a travel window (`date_from..date_to`) and journey duration (`min_stay_days..max_stay_days`). Outbound and return legs are scraped automatically within `[date_from, date_to - min_stay_days]` and `[date_from + min_stay_days, date_to]`, then paired in DuckDB by currency, stay length, and physical arrival-before-departure validity.
- **📊 Day-1 Heuristics → LightGBM Quantiles:** Get actionable `BUY_NOW` / `WATCH` / `WAIT` signals immediately from statistical heuristics, then automatically upgrade to **LightGBM Quantile Regression (`P10 / P50 / P90`)** once `≥ 40` multi-observation snapshots accumulate.
- **🔔 Multi-Channel Deal Alerts:** Powered by **Apprise** (Telegram, Discord, Email, and more) with separate 12-hour cooldowns for one-way and round-trip deals — and automatic early re-alerting if a fare drops more than 5% further.

---

## Architecture

```mermaid
flowchart LR
    subgraph Cloud["☁️ Modal.com Serverless (24/7)"]
        direction TB
        SCHED["Adaptive Scheduler<br/>(30-min cron, &lt;0.5s no-ops)"]
        C_API["Official Flight APIs<br/>(Travelpayouts / SerpApi)"]
        C_DB["Single-Writer SQLite<br/>(NVMe /tmp → atomic .backup)"]
        VOL[("Modal Volume<br/>DB + LightGBM Model")]
        ALERT["Apprise Alerts<br/>(Telegram / Discord / Email)"]

        SCHED --> C_API --> C_DB --> VOL
        C_DB --> ALERT
    end

    subgraph Local["💻 Personal PC (On-Demand)"]
        direction TB
        LIVE["Live Google Flights<br/>(fast_flights, real flight #s)"]
        L_DB[("SQLite WAL +<br/>DuckDB OLAP")]
        ML["Heuristics + LightGBM<br/>Quantile Predictor (P10/P50/P90)"]
        UI["Streamlit + Plotly<br/>Interactive Dashboard"]

        LIVE --> L_DB --> ML --> UI
    end

    VOL <-->|"Bidirectional Merge Sync<br/>(pull-db / push-db / both)<br/>preserves local scrapes"| L_DB
```

---

## Data Providers

Choose the right provider for cloud automation, local live schedules, or optional deep checks:

| Provider | Mode | Best For | Cost / Quota | Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **`travelpayouts`** *(default)* | Official REST API | 24/7 Modal Cloud collection | Free token | Travelpayouts / Aviasales Data API v3 (`limit=1000`), 1 call/month per leg, zero anti-bot friction |
| **`fast_flights`** *(recommended local)* | Live Google Flights | On-demand PC schedule & fare refresh | Free (no key) | Protobuf/`primp` fetcher, null-safe `ds:1` parser, real flight numbers (e.g. `W61495`), offline IATA → IANA UTC normalization, gentle pacing (`concurrency=2`), partial-save & 1-click UI trigger |
| **`serpapi`** | Official REST API | Live Google Flights on Modal Cloud | 250 free searches/mo | Reliable live schedules & pricing via SerpApi |
| **`kiwi`** | Official REST API | Existing Tequila API users | Requires API key | Extracts carrier flight numbers and seat availability |

> [!NOTE]
> **Unified Flight Identity & 24h Live Precedence:** `fast_flights` and `travelpayouts` map onto the same `flights` record (`airline`, `flight_number`, UTC `departure_dt`) so trajectories merge cleanly without duplicate entries. Queries automatically prefer live providers (`fast_flights`, `serpapi`, `wizz_direct`, `wizz_llm_mcp`, `kiwi`) over cached `travelpayouts` data whenever a live snapshot exists within 24 hours of a flight's newest observation.

<details>
<summary><strong>Optional Direct Scraping Providers</strong> (off by default — requires <code>ENABLE_DIRECT_SCRAPING=true</code>)</summary>

When `ENABLE_DIRECT_SCRAPING=false` (default), all direct scraping providers and their UI controls are hidden. Setting `ENABLE_DIRECT_SCRAPING=true` in `.env` unlocks:

- **`wizz_direct`**: Playwright-based Wizz Air scraper extracting Wizz Discount Club (`wdc_price`) fares and `remaining_seats`.
- **`wizz_llm_mcp`**: Semi-automatic local **LiteLLM + `@playwright/mcp`** browser agent with interactive **Pause/Resume** on manual gates when run with `--visible`.
- **`hybrid`**: Combines an API pass with a conditional `wizz_direct` deep check when fares fall near `target_max_price * HYBRID_DEEP_CHECK_THRESHOLD_RATIO` or the route low.

</details>

---

## How Buy / Watch / Wait Signals Work

FlyPriceTracker evaluates every tracked flight and round-trip pair using a two-stage pipeline:

| Stage | When Active | How It Decides |
| :--- | :--- | :--- |
| **1. Cold-Start Heuristics** | Day 1 (`< 40` multi-observation snapshots) | Triggers `BUY_NOW` on explicit target hits, seat scarcity (`≤ 3` seats within 45 days), bottom 15th percentile (`P15`), or `< 7d` last-minute LCC climbs; triggers `WAIT` when fares sit above route median with `> 21d` left. |
| **2. LightGBM Quantile Regression** | `≥ 40` multi-observation snapshots | Trains `P10`, `P50`, and `P90` models on historical booking trajectories using a chronological 80/20 split and pinball loss validation (`lgbm_quantiles.joblib`). |

For **round-trip routes**, DuckDB pairs every valid `(outbound, return)` combination, ranks options by total price, price per day, or departure, and computes combined `BUY_NOW` / `WATCH` / `WAIT` recommendations.

---

## Dashboard Tour

Launch the local **Streamlit + Plotly** workbench with `uv run --no-sync flytracker ui` (or `--sync` to merge Modal data first):

| Tab / Area | What You Can Do |
| :--- | :--- |
| **Best round trips** | Browse ranked round-trip options for tracked routes or ad-hoc corridors, filter with the stay-length slider, inspect date-coverage indicators, scan the **Outbound date × Stay length** (or **Outbound × Return date**) price matrix with `★` cheapest highlights, and plot combined price trajectories. |
| **Buy / wait signals** | Review per-flight `BUY_NOW` / `WATCH` / `WAIT` recommendations backed by `P10 / P50` floors or heuristic rationale. |
| **Trajectories & curves** | Inspect single-flight price history and 2D booking curves (fare vs. days before departure). |
| **Tracked routes** | Manage routes with inline **Edit**, **Pause/Resume**, and confirmed **Delete** actions, add routes via a **3-step guided wizard** (`1. Route & trip` → `2. Dates & stay` → `3. Target & save`), or reset the local/Modal database in the collapsible **Danger zone**. |
| **Providers** | Compare snapshot coverage and average fare breakdown by provider. |
| **Sidebar controls** | Run **Two-way sync with Modal**, **Trigger remote cloud scrape**, **Fetch live flights (`fast_flights`)** with optional **Auto-push to Modal after scrape**, and **Train quantile predictor** (with optional Modal upload). Long-running tasks run in the background with a live progress bar, elapsed timer, collapsible logs, and **Stop** button at the top of the left sidebar — locking sidebar controls and conflicting route/DB mutations while keeping read-only exploration tabs interactive, then refreshing automatically with a toast notification on completion (`Data as of HH:MM:SS UTC`). |

---

## Quickstart (Local PC)

**Prerequisites:** Python `3.12+` and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies (Streamlit UI + dev tools)
uv sync --extra local-ui --extra dev

# 2. Configure environment variables
cp .env.example .env
# Edit .env to set TRAVELPAYOUTS_API_TOKEN (free) and optional SERPAPI_API_KEY / ALERT_URLS

# 3. Explore immediately with synthetic round-trip demo data (WAW <-> LTN, 3-7d)
uv run --no-sync flytracker seed-demo
uv run --no-sync flytracker trips
uv run --no-sync flytracker train
uv run --no-sync flytracker predict
uv run --no-sync flytracker ui
```

<details>
<summary><strong>Optional extras</strong> (only needed when <code>ENABLE_DIRECT_SCRAPING=true</code>)</summary>

```bash
# For wizz_direct (Playwright browser automation)
uv sync --extra local-ui --extra browser --extra dev
uv run playwright install chromium

# For wizz_llm_mcp (LiteLLM + @playwright/mcp)
uv sync --extra local-ui --extra llm-mcp --extra dev
```

</details>

---

## Deploying 24/7 to Modal.com

```bash
# 1. Authenticate Modal CLI
uv run --no-sync modal token new

# 2. Create or refresh your Modal Secret from .env
uv run --no-sync modal secret create flytracker-secrets --from-dotenv .env --force

# 3. Deploy the 24/7 serverless collector and single-writer RPCs
uv run --no-sync flytracker deploy

# 4. Sync routes, snapshots, and models anytime between PC and Modal Cloud
uv run --no-sync flytracker sync both
```

---

## CLI Reference

```bash
# ── Routes ────────────────────────────────────────────────────────────────────
# Add or update a round-trip route (whole journey fits inside date_from..date_to)
uv run --no-sync flytracker route add WAW TFS 2027-01-04 2027-02-20 \
  --round-trip --min-days 7 --max-days 10 --airline WIZZ --currency PLN --target 650 --push-modal

# Add a one-way route & list all configured routes
uv run --no-sync flytracker route add WAW LTN 2027-01-10 2027-01-25 --target 180
uv run --no-sync flytracker route list

# ── Scraping ──────────────────────────────────────────────────────────────────
# Run a local scrape (default provider or override) and optionally push-merge to Modal
uv run --no-sync flytracker scrape --force
uv run --no-sync flytracker scrape --force --provider fast_flights --push-modal

# ── Round-Trip Deals & ML ─────────────────────────────────────────────────────
# Inspect ranked round-trip options (tracked routes or ad-hoc period)
uv run --no-sync flytracker trips
uv run --no-sync flytracker trips --origin WAW --dest TFS --from 2027-01-04 --to 2027-02-20 --min-days 7 --max-days 10

# Single-leg Buy/Wait signals & LightGBM training
uv run --no-sync flytracker predict
uv run --no-sync flytracker train --push-modal

# ── Modal Cloud Sync ──────────────────────────────────────────────────────────
uv run --no-sync flytracker sync pull-db          # Modal -> Local merge (add --overwrite to replace)
uv run --no-sync flytracker sync push-db          # Local -> Modal merge
uv run --no-sync flytracker sync both             # Full bidirectional merge sync
uv run --no-sync flytracker sync push-model       # Upload trained LightGBM model to Modal Volume
uv run --no-sync flytracker sync remote-scrape    # Trigger cloud collector immediately

# ── Dashboard ─────────────────────────────────────────────────────────────────
uv run --no-sync flytracker ui                    # Launch local Streamlit UI
uv run --no-sync flytracker ui --sync             # Merge Modal DB before launching UI
```

<details>
<summary><strong>Environment Variables Reference</strong> (from <code>.env.example</code>)</summary>

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DEFAULT_PROVIDER` | `travelpayouts` | Default provider (`travelpayouts`, `fast_flights`, `serpapi`, `kiwi`, or direct modes if enabled) |
| `ENABLE_DIRECT_SCRAPING` | `false` | Unlocks `wizz_direct`, `wizz_llm_mcp`, `hybrid`, and direct-scraping UI controls |
| `DEFAULT_CURRENCY` | `PLN` | Default currency code for new routes |
| `DEFAULT_AIRLINES` | `W6,W4,W9` | Comma-separated IATA airline codes (Wizz Air: Hungary, Malta, UK) |
| `DB_PATH` | `data/flytracker.db` | Local SQLite database path |
| `MODELS_DIR` | `data/models` | Directory for trained `lgbm_quantiles.joblib` bundles |
| `TRAVELPAYOUTS_API_TOKEN` | — | Free Travelpayouts / Aviasales Data API token |
| `TRAVELPAYOUTS_MARKET` | `pl` | Market code for Travelpayouts queries |
| `SERPAPI_API_KEY` | — | SerpApi Google Flights API key |
| `KIWI_API_KEY` | — | Kiwi.com Tequila API key |
| `ALERT_URLS` | — | Comma-separated Apprise URLs (`tgram://...`, `discord://...`, `mailto://...`) |
| `ALERT_COOLDOWN_HOURS` | `12` | Minimum hours between repeat alerts unless fare drops `> 5%` |
| `MODAL_APP_NAME` | `flypricetracker` | Modal app name |
| `MODAL_VOLUME_NAME` | `flytracker-data` | Modal Volume storing SQLite DB and ML models |
| `MODAL_SECRET_NAME` | `flytracker-secrets` | Modal Secret name created from `.env` |
| `PROXY_URL`, `BROWSER_HEADLESS`, `WIZZ_API_VERSION` | — | Direct Playwright settings (only when `ENABLE_DIRECT_SCRAPING=true`) |
| `LLM_MODEL`, `OPENAI_API_KEY`, `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MCP_MAX_STEPS`, `PLAYWRIGHT_MCP_COMMAND`, `PLAYWRIGHT_MCP_ARGS` | `gpt-4o-mini` / `40` / `npx` | LiteLLM + `@playwright/mcp` settings (only when `ENABLE_DIRECT_SCRAPING=true`) |
| `HYBRID_DEEP_CHECK_THRESHOLD_RATIO` | `1.05` | Hybrid deep-check trigger ratio against target price |

</details>

---

## Project Structure

<details>
<summary><strong>Repository layout</strong> (<code>src/flytracker/</code> &amp; <code>tests/</code>)</summary>

```text
src/flytracker/
├── config.py                    # Pydantic v2 settings & provider gating
├── cli.py                       # Typer + Rich CLI (`route`, `scrape`, `trips`, `train`, `sync`, `ui`)
├── alerts/notifier.py           # Apprise notifications (one-way & round-trip)
├── cloud/
│   ├── modal_app.py             # Modal 24/7 scheduled collector & single-writer Volume RPCs
│   ├── runner.py                # Shared scrape -> store -> evaluate -> alert cycle
│   └── scheduler.py             # Adaptive pre-computed jitter (`next_scrape_at`)
├── db/
│   ├── analytics.py             # DuckDB OLAP windows, round-trip pairing/matrix/history, 24h live preference
│   └── repository.py            # SQLite WAL repo, schema migration, atomic backup, idempotent merge & reset
├── ml/
│   ├── features.py              # Calendar & holiday feature engineering
│   ├── heuristics.py            # Cold-start statistical Buy/Watch/Wait rules
│   ├── predictor.py             # LightGBM Quantile Regression (P10 / P50 / P90)
│   └── round_trip.py            # Combined round-trip scoring & ranking
├── models/
│   ├── domain.py                # RouteConfig (`TripType`, `scrape_legs`), FlightQuote, RoundTripOption
│   ├── schema.py                # Embedded SQLite schema for wheel & Modal portability
│   └── db_schema.sql            # Reference SQLite DDL
├── providers/
│   ├── airports_tz.py           # Offline IATA -> IANA timezone UTC converter
│   ├── base.py                  # Provider protocol, factory & direct-scraping guard
│   ├── travelpayouts.py         # Official Travelpayouts Data API v3 (`limit=1000`)
│   ├── fast_flights_provider.py # Live Google Flights (`ds:1` safe parser, real flight #s, gentle pacing)
│   ├── serpapi_flights.py       # Official SerpApi Google Flights REST API
│   ├── kiwi_tequila.py          # Official Kiwi Tequila REST API
│   ├── wizzair_direct.py        # Optional Playwright Wizz Air scraper (`ENABLE_DIRECT_SCRAPING=true`)
│   ├── wizzair_mcp_llm.py       # Optional local LiteLLM + @playwright/mcp agent (`ENABLE_DIRECT_SCRAPING=true`)
│   └── hybrid.py                # Optional API + direct deep-check hybrid provider
├── sync/modal_sync.py           # Modal Volume/RPC client (pull-merge, push-merge, two-way sync, route CRUD)
└── ui/
    ├── app.py                   # Streamlit + Plotly dashboard
    └── task_runner.py           # Thread-safe background task controller (progress & cooperative cancel)

tests/                           # 48 unit, integration, CLI & headless Streamlit AppTest tests
```

</details>

---

## Development & Testing

```bash
uv run --no-sync ruff check src tests
uv run --no-sync pytest -v
```
