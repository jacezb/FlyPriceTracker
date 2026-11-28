"""Modal.com serverless deployment module for 24/7 flight price tracking.

Deploy with:
    modal deploy src/flytracker/cloud/modal_app.py

Key Modal-specific safeguards implemented here:
- Two-tier container images (`api_image` fast lightweight image vs `browser_image` with Playwright)
- `max_containers=1` on volume-writing functions to guarantee single-writer SQLite safety
- Local NVMe `/tmp/flytracker.db` scratch execution + atomic SQLite `.backup()` + `volume.commit()`
- Pre-computed jitter via `tracked_routes.next_scrape_at` for <0.5s no-op exits (near-zero credit usage)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import modal

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

APP_NAME = os.getenv("MODAL_APP_NAME", "flypricetracker")
VOLUME_NAME = os.getenv("MODAL_VOLUME_NAME", "flytracker-data")
SECRET_NAME = os.getenv("MODAL_SECRET_NAME", "flytracker-secrets")

VOL_MOUNT_PATH = Path("/vol")
VOL_DB_PATH = VOL_MOUNT_PATH / "flytracker.db"
VOL_MODELS_DIR = VOL_MOUNT_PATH / "models"
SCRATCH_DB_PATH = Path("/tmp/flytracker.db")

app = modal.App(APP_NAME)
flytracker_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Shared Python dependency layer (add_local_python_source MUST be added last!)
_base_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "apprise>=1.9.0",
    "duckdb>=1.1.0",
    "fast-flights>=3.1.0",
    "holidays>=0.60",
    "httpx>=0.27.0",
    "joblib>=1.4.0",
    "lightgbm>=4.5.0",
    "numpy>=2.0.0",
    "pandas>=2.2.0",
    "pydantic>=2.9.0",
    "pydantic-settings>=2.6.0",
    "scikit-learn>=1.5.0",
)

# Lightweight image for fast-flights & Official API providers — cold starts in <0.4s
api_image = _base_image.add_local_python_source("flytracker")

# Browser-enabled image for Wizz Air direct scraping (`wizz_direct` or `hybrid` mode)
browser_image = _base_image.run_commands(
    "pip install playwright>=1.49.0",
    "playwright install --with-deps chromium",
).add_local_python_source("flytracker")

# Select image at deploy time based on configured provider mode (defaults to lightweight api_image)
_ENABLE_DIRECT_SCRAPING = os.getenv("ENABLE_DIRECT_SCRAPING", "false").lower() in (
    "1",
    "true",
    "yes",
)
_DEPLOY_PROVIDER = os.getenv("DEFAULT_PROVIDER", "travelpayouts").lower()
_ACTIVE_IMAGE = (
    browser_image
    if _ENABLE_DIRECT_SCRAPING and _DEPLOY_PROVIDER in ("wizz_direct", "hybrid")
    else api_image
)


def _load_modal_settings():
    from flytracker.config import Settings

    return Settings(
        db_path=SCRATCH_DB_PATH,
        models_dir=VOL_MODELS_DIR,
    )


def _prepare_scratch_db() -> Path:
    from flytracker.db.repository import FlightRepository

    flytracker_volume.reload()
    if SCRATCH_DB_PATH.exists():
        SCRATCH_DB_PATH.unlink()
    return FlightRepository.copy_from_volume(VOL_DB_PATH, SCRATCH_DB_PATH)


async def _prepare_scratch_db_async() -> Path:
    from flytracker.db.repository import FlightRepository

    await flytracker_volume.reload.aio()
    if SCRATCH_DB_PATH.exists():
        SCRATCH_DB_PATH.unlink()
    return FlightRepository.copy_from_volume(VOL_DB_PATH, SCRATCH_DB_PATH)


def _commit_scratch_db(repo) -> None:
    repo.atomic_backup_to(VOL_DB_PATH)
    flytracker_volume.commit()


async def _commit_scratch_db_async(repo) -> None:
    repo.atomic_backup_to(VOL_DB_PATH)
    await flytracker_volume.commit.aio()


@app.function(
    image=_ACTIVE_IMAGE,
    volumes={str(VOL_MOUNT_PATH): flytracker_volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    schedule=modal.Period(minutes=30),
    max_containers=1,
    timeout=300,
)
async def scheduled_scrape(
    force_all: bool = False,
    provider_override: str | None = None,
) -> dict[str, Any]:
    """Scheduled 24/7 collector heartbeat.

    Checks if any tracked route has reached `next_scrape_at`; exits immediately in <0.5s
    if no routes are due so Modal scales to zero with minimal credit usage.
    """
    from flytracker.cloud.runner import run_collection_cycle
    from flytracker.config import ProviderMode
    from flytracker.db.repository import FlightRepository

    await _prepare_scratch_db_async()
    settings = _load_modal_settings()
    repo = FlightRepository(SCRATCH_DB_PATH)

    if not force_all and not repo.get_due_routes():
        return {"status": "idle", "routes_checked": 0}

    override_enum = ProviderMode(provider_override) if provider_override else None
    summary = await run_collection_cycle(
        repository=repo,
        settings=settings,
        force_all=force_all,
        provider_override=override_enum,
        send_alerts=True,
    )
    await _commit_scratch_db_async(repo)
    return summary.model_dump()


@app.function(
    image=api_image,
    volumes={str(VOL_MOUNT_PATH): flytracker_volume},
    max_containers=1,
    timeout=60,
)
def upsert_route_remote(route_payload: dict[str, Any]) -> dict[str, Any]:
    """Safely add or update a tracked route on the Modal Volume under single-writer lock."""
    from flytracker.db.repository import FlightRepository
    from flytracker.models.domain import RouteConfig

    _prepare_scratch_db()
    repo = FlightRepository(SCRATCH_DB_PATH)
    saved = repo.add_or_update_route(RouteConfig.model_validate(route_payload))
    _commit_scratch_db(repo)
    return saved.model_dump(mode="json")


@app.function(
    image=api_image,
    volumes={str(VOL_MOUNT_PATH): flytracker_volume},
    max_containers=1,
    timeout=60,
)
def update_route_remote(
    route_id: int,
    route_payload: dict[str, Any],
    reset_schedule: bool = False,
) -> dict[str, Any]:
    """Safely update an existing tracked route by ID on the Modal Volume."""
    from flytracker.db.repository import FlightRepository
    from flytracker.models.domain import RouteConfig

    _prepare_scratch_db()
    repo = FlightRepository(SCRATCH_DB_PATH)
    parsed = RouteConfig.model_validate(route_payload)
    if repo.get_route(route_id) is not None:
        saved = repo.update_route(route_id, parsed, reset_schedule=reset_schedule)
    else:
        saved = repo.add_or_update_route(parsed)
    _commit_scratch_db(repo)
    return saved.model_dump(mode="json")


@app.function(
    image=api_image,
    volumes={str(VOL_MOUNT_PATH): flytracker_volume},
    max_containers=1,
    timeout=60,
)
def set_route_active_remote(route_id: int, is_active: bool) -> dict[str, Any]:
    """Safely pause or resume a route on the Modal Volume."""
    from flytracker.db.repository import FlightRepository

    _prepare_scratch_db()
    repo = FlightRepository(SCRATCH_DB_PATH)
    repo.set_route_active(route_id, is_active)
    _commit_scratch_db(repo)
    return {"route_id": route_id, "is_active": is_active}


@app.function(
    image=api_image,
    volumes={str(VOL_MOUNT_PATH): flytracker_volume},
    max_containers=1,
    timeout=60,
)
def delete_route_remote(route_id: int) -> dict[str, Any]:
    """Safely delete a route on the Modal Volume."""
    from flytracker.db.repository import FlightRepository

    _prepare_scratch_db()
    repo = FlightRepository(SCRATCH_DB_PATH)
    repo.delete_route(route_id)
    _commit_scratch_db(repo)
    return {"deleted_route_id": route_id}


@app.function(
    image=api_image,
    volumes={str(VOL_MOUNT_PATH): flytracker_volume},
    max_containers=1,
    timeout=60,
)
def reset_database_remote(keep_routes: bool = False) -> dict[str, int]:
    """Safely reset collected data (and optionally routes) on the Modal Volume."""
    from flytracker.db.repository import FlightRepository

    _prepare_scratch_db()
    repo = FlightRepository(SCRATCH_DB_PATH)
    deleted = repo.reset_database(keep_routes=keep_routes)
    _commit_scratch_db(repo)
    return deleted


@app.function(
    image=api_image,
    volumes={str(VOL_MOUNT_PATH): flytracker_volume},
    max_containers=1,
    timeout=120,
)
def merge_db_remote(compressed_db: bytes) -> dict[str, int]:
    """Safely merge a gzipped local SQLite DB into the Modal Volume DB under single-writer lock."""
    import gzip

    from flytracker.db.repository import FlightRepository

    _prepare_scratch_db()
    incoming_path = Path("/tmp/incoming_merge.db")
    incoming_path.write_bytes(gzip.decompress(compressed_db))
    try:
        repo = FlightRepository(SCRATCH_DB_PATH)
        added = repo.merge_from(incoming_path)
        _commit_scratch_db(repo)
        return added
    finally:
        if incoming_path.exists():
            incoming_path.unlink(missing_ok=True)


@app.local_entrypoint()
def main(force_all: bool = True, provider: str | None = None) -> None:
    """Manual CLI entrypoint: `modal run src/flytracker/cloud/modal_app.py`."""
    result = scheduled_scrape.remote(force_all=force_all, provider_override=provider)
    print(result)

