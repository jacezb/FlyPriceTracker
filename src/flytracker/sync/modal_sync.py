"""Modal Volume & RPC synchronization client for the on-demand local PC dashboard."""

from __future__ import annotations

import gzip
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

from flytracker.config import ProviderMode, Settings
from flytracker.db.repository import FlightRepository
from flytracker.ml.predictor import MODEL_FILENAME
from flytracker.models.domain import RouteConfig

logger = logging.getLogger(__name__)


class SyncError(RuntimeError):
    """Raised when synchronization with Modal cloud fails."""


class ModalSyncClient:
    """Synchronizes SQLite database, routes, and ML models with Modal.com."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.last_merge_stats: dict[str, int] | None = None

    def _download_volume_db_to(self, staging: Path) -> None:
        """Download `flytracker.db` from Modal Volume into `staging` via SDK or CLI fallback."""
        try:
            import modal

            vol = modal.Volume.from_name(self.settings.modal_volume_name)
            with open(staging, "wb") as fh:
                fh.writelines(vol.read_file("flytracker.db"))
        except Exception as sdk_exc:
            if staging.exists():
                staging.unlink(missing_ok=True)
            cmd = [
                "modal",
                "volume",
                "get",
                "--force",
                self.settings.modal_volume_name,
                "flytracker.db",
                str(staging),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise SyncError(
                    f"Failed to pull DB from Modal volume '{self.settings.modal_volume_name}'. "
                    f"Ensure `modal token new` and `modal deploy` were run. "
                    f"SDK error: {sdk_exc}; CLI stderr: {proc.stderr.strip()}"
                ) from sdk_exc

    def pull_db(self, *, overwrite: bool = False) -> Path:
        """Download the latest `flytracker.db` from Modal Volume and merge into local disk.

        By default (`overwrite=False`), new cloud routes, flights, snapshots, and alerts are
        merged into the existing local SQLite DB so locally scraped data (e.g. `fast_flights`)
        is preserved. When no local DB exists yet or `overwrite=True`, replaces the file directly.
        """
        target = Path(self.settings.db_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_suffix(".sync.tmp")
        self.last_merge_stats = None

        try:
            self._download_volume_db_to(staging)
            if overwrite or not target.exists():
                os.replace(staging, target)
                # Ensure schema migrations are applied on the pulled copy
                FlightRepository(target)
                return target

            repo = FlightRepository(target)
            self.last_merge_stats = repo.merge_from(staging)
            return target
        finally:
            if staging.exists():
                staging.unlink(missing_ok=True)

    def push_merge_db(self) -> dict[str, int]:
        """Compress a clean backup of local SQLite DB and merge it into Modal Cloud Volume."""
        local_db = Path(self.settings.db_path)
        if not local_db.exists():
            raise SyncError(f"Local database not found at {local_db}.")

        staging = local_db.with_suffix(".push.tmp")
        try:
            repo = FlightRepository(local_db)
            repo.atomic_backup_to(staging)
            compressed = gzip.compress(staging.read_bytes(), compresslevel=6)
        finally:
            if staging.exists():
                staging.unlink(missing_ok=True)

        try:
            import modal

            fn = modal.Function.from_name(self.settings.modal_app_name, "merge_db_remote")
            return dict(fn.remote(compressed))
        except Exception as exc:
            raise SyncError(
                f"Failed to push & merge local DB to Modal app '{self.settings.modal_app_name}'. "
                f"Ensure you have re-deployed Modal (`flytracker deploy`). Error: {exc}"
            ) from exc

    def two_way_sync(self) -> dict[str, dict[str, int] | None]:
        """Run bidirectional merge sync: Modal -> Local, then Local -> Modal."""
        self.pull_db(overwrite=False)
        pulled = self.last_merge_stats
        pushed = self.push_merge_db()
        return {"pulled": pulled, "pushed": pushed}

    def push_model(self) -> str:
        """Upload locally trained LightGBM quantile model to Modal Volume."""
        local_model = Path(self.settings.models_dir) / MODEL_FILENAME
        if not local_model.exists():
            raise SyncError(f"Trained model not found at {local_model}. Run `flytracker train` first.")

        remote_path = f"models/{MODEL_FILENAME}"
        try:
            import modal

            vol = modal.Volume.from_name(self.settings.modal_volume_name, create_if_missing=True)
            with vol.batch_upload(force=True) as batch:
                batch.put_file(str(local_model), f"/{remote_path}")
            return remote_path
        except Exception as exc:
            raise SyncError(f"Failed to upload model to Modal volume: {exc}") from exc

    def push_route(self, route: RouteConfig) -> dict[str, Any]:
        """Push a route upsert to the deployed Modal app under its single-writer lock."""
        try:
            import modal

            fn = modal.Function.from_name(self.settings.modal_app_name, "upsert_route_remote")
            return dict(fn.remote(route.model_dump(mode="json")))
        except Exception as exc:
            raise SyncError(
                f"Failed to push route to Modal app '{self.settings.modal_app_name}': {exc}"
            ) from exc

    def update_route(
        self,
        route_id: int,
        route: RouteConfig,
        *,
        reset_schedule: bool = False,
    ) -> dict[str, Any]:
        """Update an existing route on Modal Cloud under its single-writer lock."""
        try:
            import modal

            fn = modal.Function.from_name(self.settings.modal_app_name, "update_route_remote")
            return dict(
                fn.remote(
                    route_id,
                    route.model_dump(mode="json"),
                    reset_schedule=reset_schedule,
                )
            )
        except Exception as exc:
            raise SyncError(
                f"Failed to update route #{route_id} on Modal app '{self.settings.modal_app_name}': {exc}"
            ) from exc

    def set_route_active(self, route_id: int, is_active: bool) -> dict[str, Any]:
        """Pause or resume a route on Modal Cloud under its single-writer lock."""
        try:
            import modal

            fn = modal.Function.from_name(self.settings.modal_app_name, "set_route_active_remote")
            return dict(fn.remote(route_id, is_active))
        except Exception as exc:
            raise SyncError(
                f"Failed to update active state for route #{route_id} on Modal app "
                f"'{self.settings.modal_app_name}': {exc}"
            ) from exc

    def delete_route(self, route_id: int) -> dict[str, Any]:
        """Delete a tracked route on Modal Cloud under its single-writer lock."""
        try:
            import modal

            fn = modal.Function.from_name(self.settings.modal_app_name, "delete_route_remote")
            return dict(fn.remote(route_id))
        except Exception as exc:
            raise SyncError(
                f"Failed to delete route #{route_id} on Modal app '{self.settings.modal_app_name}': {exc}"
            ) from exc

    def reset_database(self, *, keep_routes: bool = False) -> dict[str, int]:
        """Reset collected snapshots (and optionally routes) on Modal Cloud."""
        try:
            import modal

            fn = modal.Function.from_name(self.settings.modal_app_name, "reset_database_remote")
            return dict(fn.remote(keep_routes=keep_routes))
        except Exception as exc:
            raise SyncError(
                f"Failed to reset database on Modal app '{self.settings.modal_app_name}': {exc}"
            ) from exc

    def trigger_remote_scrape(
        self,
        force_all: bool = True,
        provider_override: ProviderMode | None = None,
    ) -> dict[str, Any]:
        """Trigger an immediate scrape run on Modal cloud."""
        try:
            import modal

            fn = modal.Function.from_name(self.settings.modal_app_name, "scheduled_scrape")
            return dict(
                fn.remote(
                    force_all=force_all,
                    provider_override=provider_override.value if provider_override else None,
                )
            )
        except Exception as exc:
            raise SyncError(
                f"Failed to trigger remote scrape on Modal app '{self.settings.modal_app_name}': {exc}"
            ) from exc

