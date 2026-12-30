"""Interactive Streamlit + Plotly dashboard (runs on-demand on your personal PC)."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import shutil
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from flytracker.cloud.runner import run_collection_cycle
from flytracker.config import ProviderMode, Settings, get_settings
from flytracker.db.analytics import FlightAnalytics
from flytracker.db.repository import FlightRepository
from flytracker.ml.predictor import PricePredictor
from flytracker.ml.round_trip import evaluate_round_trip_options
from flytracker.models.domain import (
    FlightQuote,
    RouteConfig,
    ScrapeRunSummary,
    SignalAction,
    TripType,
)
from flytracker.providers.base import ProviderError, resolve_airline_codes
from flytracker.providers.wizzair_direct import WizzAirDirectProvider
from flytracker.providers.wizzair_mcp_llm import McpRunController
from flytracker.sync.modal_sync import ModalSyncClient, SyncError
from flytracker.ui.task_runner import (
    BackgroundTaskController,
    TaskContext,
    TaskResult,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

st.set_page_config(
    page_title="FlyPriceTracker",
    page_icon=":material/flight_takeoff:",
    layout="wide",
)


def _is_playwright_installed() -> bool:
    """Return True if playwright is available in the current Python environment."""
    return importlib.util.find_spec("playwright") is not None


def _missing_llm_mcp_requirements(settings: Settings) -> list[str]:
    """Return list of missing local prerequisites for LLM + Playwright MCP mode."""
    missing: list[str] = []
    if importlib.util.find_spec("mcp") is None:
        missing.append("mcp")
    if importlib.util.find_spec("litellm") is None:
        missing.append("litellm")
    if shutil.which(settings.playwright_mcp_command) is None:
        missing.append(f"CLI command '{settings.playwright_mcp_command}'")
    return missing


@st.fragment(run_every=1.5)
def _render_mcp_live_status() -> None:
    """Poll the background McpRunController and provide semi-automatic Resume/Abort controls."""
    controller: McpRunController | None = st.session_state.get("mcp_run_controller")
    if controller is None:
        return

    snap = controller.get_snapshot()
    status = snap["status"]
    if status == "idle":
        return

    if status == "running":
        st.info(
            "LLM agent is navigating Wizz Air via Playwright MCP. Logs stream below.",
            title="Agent running",
        )
        if st.button(
            "Stop and close browser",
            icon=":material/stop_circle:",
            key="btn_mcp_abort_running",
        ):
            controller.abort()
            st.rerun()

    elif status == "paused_for_human":
        st.warning(
            snap["pause_reason"]
            or "Complete the required click/interaction in the visible Chromium window, then click Resume.",
            title="Manual action needed in Chromium",
        )
        with st.container(horizontal=True):
            if st.button(
                "Resume agent",
                type="primary",
                icon=":material/play_arrow:",
                key="btn_mcp_resume",
            ):
                controller.resume()
                st.rerun()
            if st.button(
                "Stop and close browser",
                icon=":material/stop_circle:",
                key="btn_mcp_abort_paused",
            ):
                controller.abort()
                st.rerun()

    elif status == "completed":
        quotes: list[FlightQuote] = snap["quotes"]
        inserted: int = snap["inserted_count"]
        if quotes:
            st.success(
                f"LLM agent collected {len(quotes)} quote(s) and saved {inserted} snapshot(s)."
            )
            results_df = pd.DataFrame(
                [
                    {
                        "Flight": q.flight_number,
                        "Route": f"{q.origin_iata} -> {q.destination_iata}",
                        "Departure (UTC)": q.departure_dt.strftime("%Y-%m-%d %H:%M"),
                        "Regular price": q.regular_price,
                        "WDC price": q.wdc_price,
                        "Currency": q.currency,
                        "Seats left": q.remaining_seats,
                        "Promo": q.is_promo_active,
                    }
                    for q in quotes
                ]
            )
            st.dataframe(
                results_df,
                width="stretch",
                hide_index=True,
                alt="Extracted flight quotes from LLM Playwright MCP run",
            )
        else:
            st.info("Agent finished with no matching direct flights found for these dates.")

    elif status == "aborted":
        st.warning(snap["error_message"] or "Session aborted by user.", title="Agent stopped")

    elif status == "error":
        st.error(snap["error_message"] or "Unknown LLM/MCP error.", title="Agent error")

    if snap["logs"]:
        with st.expander("Live LLM + Playwright MCP logs", expanded=True):
            st.code("\n".join(snap["logs"]), language="text")


def _run_async_in_thread(coro: Any) -> Any:
    """Run an async coroutine in an isolated thread with a Playwright-compatible event loop.

    On Windows, Streamlit's Tornado loop uses SelectorEventLoop, whereas Playwright needs
    ProactorEventLoop to spawn browser subprocesses cleanly.
    """

    def _runner() -> Any:
        if sys.platform == "win32":
            loop = asyncio.ProactorEventLoop()
        else:
            loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_runner).result()


def _get_bg_controller() -> BackgroundTaskController:
    controller: BackgroundTaskController | None = st.session_state.get("bg_task_controller")
    if controller is None:
        controller = BackgroundTaskController()
        st.session_state["bg_task_controller"] = controller
    return controller


def _is_mcp_task_active() -> bool:
    controller: McpRunController | None = st.session_state.get("mcp_run_controller")
    if controller is None:
        return False
    return controller.get_snapshot()["status"] in ("running", "paused_for_human")


def _is_any_task_active() -> bool:
    return _get_bg_controller().is_active() or _is_mcp_task_active()


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _mark_data_refreshed() -> None:
    st.session_state["last_data_refresh_utc"] = datetime.now(UTC).strftime("%H:%M:%S UTC")


def _get_last_refresh_label() -> str:
    if "last_data_refresh_utc" not in st.session_state:
        _mark_data_refreshed()
    return str(st.session_state["last_data_refresh_utc"])


def _render_task_flash() -> None:
    toast_msg = st.session_state.pop("pending_toast", None)
    if toast_msg:
        text, icon = toast_msg
        st.toast(text, icon=icon)

    flash = st.session_state.pop("task_flash", None)
    if not flash:
        return
    level = flash.get("level", "info")
    message = flash.get("message", "")
    logs = flash.get("logs") or []
    if level == "success":
        st.success(message, icon=":material/check_circle:")
    elif level == "warning":
        st.warning(message, icon=":material/warning:")
    elif level == "error":
        st.error(message, icon=":material/error:")
    else:
        st.info(message, icon=":material/info:")
    if logs:
        with st.expander("Last task logs", expanded=False):
            st.code("\n".join(logs), language="text")


@st.fragment(run_every=0.5)
def _render_sidebar_task_banner() -> None:
    """Render a compact progress and Stop card at the top of the sidebar while a task runs."""
    controller = _get_bg_controller()
    snap = controller.get_snapshot()

    if snap.is_terminal:
        done = controller.consume_completion()
        if done is not None:
            message = done.result_message or done.error_message or f"{done.label} finished."
            if done.status == "error" and done.error_message:
                message = f"{done.label} failed: {done.error_message}"
            st.session_state["task_flash"] = {
                "level": done.result_level,
                "message": message,
                "logs": list(done.logs),
            }
            toast_icon = {
                "success": ":material/check_circle:",
                "warning": ":material/warning:",
                "error": ":material/error:",
            }.get(done.result_level, ":material/info:")
            toast_prefix = (
                "Data updated — "
                if done.status == "completed" and done.kind != "train_model"
                else ""
            )
            st.session_state["pending_toast"] = (f"{toast_prefix}{message}", toast_icon)
            _mark_data_refreshed()
            if done.kind in ("wizz_direct_sidebar", "wizz_direct_tab") and done.logs:
                st.session_state["last_local_wizz_logs"] = list(done.logs)
            if done.kind == "wizz_direct_tab" and done.extra.get("quotes") is not None:
                st.session_state["last_local_wizz_quotes"] = done.extra["quotes"]
            st.rerun()
        return

    if not snap.is_active:
        return

    with st.container(border=True, gap="xsmall"):
        is_cancelling = snap.status == "cancelling"
        elapsed = _format_elapsed(snap.elapsed_seconds)
        icon = ":material/hourglass_bottom:" if is_cancelling else ":material/sync:"

        with st.container(
            horizontal=True,
            vertical_alignment="center",
            horizontal_alignment="distribute",
            wrap=False,
        ):
            with st.container(horizontal=True, vertical_alignment="center", gap="xsmall", wrap=False):
                st.markdown(icon)
                st.badge(elapsed, color="orange" if is_cancelling else "blue")

            if st.button(
                "Stopping" if is_cancelling else "Stop",
                type="primary",
                icon=":material/stop_circle:",
                disabled=is_cancelling,
                key="btn_stop_active_task",
            ):
                controller.cancel()
                st.rerun()

        if snap.progress is not None:
            st.progress(snap.progress)
        else:
            st.caption("In progress...")

        st.caption(snap.phase or snap.label)


def _execute_local_wizz_scrape(
    settings: Settings,
    repo: FlightRepository,
    routes: list[RouteConfig],
    *,
    headless: bool = True,
    api_version_override: str | None = None,
    task_ctx: TaskContext | None = None,
) -> tuple[list[FlightQuote], int, list[str], list[str]]:
    """Run WizzAirDirectProvider locally from this PC, returning quotes, count, errors, and logs."""
    logs: list[str] = []

    def _log(line: str) -> None:
        logs.append(line)
        if task_ctx is not None:
            task_ctx.append_log(line)

    local_settings = settings.model_copy(
        update={
            "browser_headless": headless,
            "wizz_api_version": (
                api_version_override.strip()
                if api_version_override and api_version_override.strip()
                else settings.wizz_api_version
            ),
        }
    )
    provider = WizzAirDirectProvider(settings=local_settings, log_callback=_log)

    all_legs = [leg for route in routes for leg in route.scrape_legs()]
    total_legs = max(1, len(all_legs))

    async def _scrape_all() -> tuple[list[FlightQuote], list[str]]:
        collected: list[FlightQuote] = []
        errors: list[str] = []
        for idx, leg in enumerate(all_legs):
            if task_ctx is not None and task_ctx.is_cancelled():
                _log("[CANCELLED] Stopped by user before next leg.")
                break
            if task_ctx is not None:
                task_ctx.report_progress(
                    f"Scraping {leg.origin_iata} -> {leg.destination_iata} ({idx + 1}/{total_legs})",
                    idx / total_legs,
                )
            try:
                quotes = await provider.fetch_quotes(leg)
                collected.extend(quotes)
            except ProviderError as exc:
                msg = f"{leg.origin_iata} -> {leg.destination_iata}: {exc}"
                _log(f"[ERROR] {msg}")
                errors.append(msg)
            except Exception as exc:  # noqa: BLE001 - capture full traceback for diagnostics
                tb = traceback.format_exc()
                msg = f"{leg.origin_iata} -> {leg.destination_iata}: {type(exc).__name__}: {exc}"
                _log(f"[ERROR] {msg}\n{tb}")
                errors.append(msg)
        return collected, errors

    if task_ctx is not None:
        quotes, errors = task_ctx.run_async(_scrape_all())
    else:
        quotes, errors = _run_async_in_thread(_scrape_all())
    inserted, _ = repo.insert_quotes(quotes)
    _log(f"[DB] Inserted {inserted} snapshot(s) into {repo.db_path}")
    return quotes, inserted, errors, logs


def _execute_local_fast_flights_scrape(
    settings: Settings,
    repo: FlightRepository,
    *,
    task_ctx: TaskContext | None = None,
) -> ScrapeRunSummary:
    """Run a local `fast_flights` collection cycle across all active routes."""
    coro = run_collection_cycle(
        repository=repo,
        settings=settings,
        force_all=True,
        provider_override=ProviderMode.FAST_FLIGHTS,
        send_alerts=False,
        inter_route_jitter_seconds=(0.5, 1.5),
        progress_callback=task_ctx.report_progress if task_ctx is not None else None,
        cancel_check=task_ctx.is_cancelled if task_ctx is not None else None,
    )
    if task_ctx is not None:
        return task_ctx.run_async(coro)
    return _run_async_in_thread(coro)


def _sidebar_section_for_kind(kind: str, *, direct_enabled: bool) -> str:
    if kind in ("two_way_sync", "remote_scrape"):
        return "modal_sync"
    if kind in ("wizz_direct_sidebar", "wizz_direct_tab"):
        return "local_wizz" if direct_enabled else "local_live"
    if kind == "train_model":
        return "ml_model"
    return "local_live"


def _render_sidebar(settings: Settings, repo: FlightRepository, *, is_busy: bool = False) -> None:
    st.sidebar.title(":material/flight_takeoff: FlyPriceTracker")
    st.sidebar.caption(
        f"Default provider: **`{settings.default_provider.value}`** | DB: `{settings.db_path}`"
    )

    controller = _get_bg_controller()
    bg_snap = controller.get_snapshot()
    active_section = (
        _sidebar_section_for_kind(bg_snap.kind, direct_enabled=settings.enable_direct_scraping)
        if (bg_snap.is_active or bg_snap.is_terminal)
        else None
    )

    st.sidebar.subheader(":material/cloud_sync: Modal.com cloud sync")
    if active_section == "modal_sync":
        with st.sidebar:
            _render_sidebar_task_banner()
    sync_client = ModalSyncClient(settings)
    sync_flash = st.session_state.pop("sidebar_sync_flash", None)
    if sync_flash:
        st.sidebar.success(sync_flash)

    if st.sidebar.button(
        "Two-way sync with Modal",
        icon=":material/sync:",
        width="stretch",
        key="btn_two_way_sync_modal",
        disabled=is_busy,
        help=(
            "Merges new Modal Cloud snapshots into your local DB and pushes your local "
            "snapshots (e.g. fast_flights) back to Modal without overwriting either side."
        ),
    ):
        def _two_way_worker(ctx: TaskContext) -> TaskResult:
            ctx.report_progress("Pulling & merging Modal Cloud database...", None)
            res = sync_client.two_way_sync()
            pulled = res.get("pulled") or {"flights": 0, "snapshots": 0}
            pushed = res.get("pushed") or {"flights": 0, "snapshots": 0}
            return TaskResult(
                message=(
                    f"Two-way sync complete — pulled +{pulled['snapshots']} / "
                    f"pushed +{pushed['snapshots']} snapshot(s)."
                ),
                level="success",
            )

        controller.start(
            kind="two_way_sync",
            label="Two-way sync with Modal Cloud",
            worker_fn=_two_way_worker,
            initial_phase="Connecting to Modal Cloud...",
        )
        st.rerun()

    if st.sidebar.button(
        "Trigger remote cloud scrape",
        icon=":material/rocket_launch:",
        width="stretch",
        key="btn_trigger_remote_scrape",
        disabled=is_busy,
    ):
        def _remote_worker(ctx: TaskContext) -> TaskResult:
            ctx.report_progress("Running remote scrape on Modal Cloud...", None)
            res = sync_client.trigger_remote_scrape(force_all=True)
            return TaskResult(
                message=f"Cloud scrape finished: {res}",
                level="success",
            )

        controller.start(
            kind="remote_scrape",
            label="Remote Modal Cloud scrape",
            worker_fn=_remote_worker,
            initial_phase="Triggering remote Modal function...",
        )
        st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader(":material/travel_explore: Local live scrape")
    if active_section == "local_live":
        with st.sidebar:
            _render_sidebar_task_banner()
    ff_flash = st.session_state.pop("sidebar_fast_flights_flash", None)
    if ff_flash:
        level, msg = ff_flash
        if level == "warning":
            st.sidebar.warning(msg)
        else:
            st.sidebar.success(msg)

    ff_auto_push = st.sidebar.checkbox(
        "Auto-push to Modal after scrape",
        value=False,
        key="chk_ff_auto_push_modal",
        disabled=is_busy,
        help="Automatically merge newly collected local fast_flights snapshots into Modal Cloud.",
    )

    if st.sidebar.button(
        "Fetch live flights (fast_flights)",
        icon=":material/flight_takeoff:",
        width="stretch",
        key="btn_sidebar_local_fast_flights",
        disabled=is_busy,
        help=(
            "Queries Google Flights live from your PC for all active routes "
            "(both directions for round trips) with gentle pacing and saves snapshots locally."
        ),
    ):
        active_routes = repo.list_routes(active_only=True)
        if not active_routes:
            st.sidebar.warning("No active routes found. Add a route in Tracked routes first.")
        else:
            def _ff_worker(ctx: TaskContext) -> TaskResult:
                summary = _execute_local_fast_flights_scrape(
                    settings=settings,
                    repo=repo,
                    task_ctx=ctx,
                )
                logs = list(summary.errors)
                if ctx.is_cancelled():
                    return TaskResult(
                        message=(
                            f"Stopped fast_flights scrape. Saved {summary.snapshots_inserted} "
                            f"snapshot(s) across {summary.routes_checked} route(s)."
                        ),
                        level="warning",
                        logs=logs,
                    )
                if summary.snapshots_inserted > 0:
                    msg = (
                        f"Saved {summary.snapshots_inserted} live fast_flights snapshot(s) "
                        f"across {summary.routes_checked} route(s)."
                    )
                    level: Literal["success", "warning"] = "success"
                    if ff_auto_push and not ctx.is_cancelled():
                        ctx.report_progress("Pushing new snapshots to Modal Cloud...", 0.95)
                        try:
                            pushed = sync_client.push_merge_db()
                            msg += f" Pushed +{pushed['snapshots']} snapshot(s) to Modal."
                        except SyncError as exc:
                            level = "warning"
                            msg += f" (Modal push failed: {exc})"
                    return TaskResult(message=msg, level=level, logs=logs)
                return TaskResult(
                    message=(
                        f"Completed fast_flights scrape ({summary.quotes_collected} quotes, "
                        f"{len(summary.errors)} error(s))."
                    ),
                    level="error" if summary.errors else "info",
                    logs=logs,
                )

            controller.start(
                kind="fast_flights",
                label="Fetching live flights (fast_flights)",
                worker_fn=_ff_worker,
                initial_phase="Preparing active routes...",
            )
            st.rerun()

    if settings.enable_direct_scraping:
        st.sidebar.divider()
        st.sidebar.subheader(":material/travel_explore: Local Wizz Air scrape")
        if active_section == "local_wizz":
            with st.sidebar:
                _render_sidebar_task_banner()
        sidebar_visible_browser = st.sidebar.toggle(
            "Show browser window",
            value=False,
            key="sidebar_wizz_visible_browser",
            disabled=is_busy,
            help="Run Chromium visibly on your PC instead of headless mode.",
        )
        if st.sidebar.button(
            "Scrape active routes locally",
            icon=":material/language:",
            width="stretch",
            key="btn_sidebar_local_wizz",
            disabled=is_busy,
        ):
            active_routes = repo.list_routes(active_only=True)
            if not active_routes:
                st.sidebar.warning("No active routes found. Add a route first.")
            else:
                def _wizz_sidebar_worker(ctx: TaskContext) -> TaskResult:
                    quotes, inserted, errors, logs = _execute_local_wizz_scrape(
                        settings=settings,
                        repo=repo,
                        routes=active_routes,
                        headless=not sidebar_visible_browser,
                        task_ctx=ctx,
                    )
                    if ctx.is_cancelled():
                        return TaskResult(
                            message=f"Stopped local Wizz Air scrape. Saved {inserted} snapshot(s).",
                            level="warning",
                            logs=logs,
                        )
                    if inserted > 0:
                        return TaskResult(
                            message=f"Saved {inserted} local Wizz Air snapshot(s).",
                            level="warning" if errors else "success",
                            logs=logs,
                        )
                    return TaskResult(
                        message=(
                            f"Completed local Wizz Air scrape ({len(quotes)} quotes, "
                            f"{len(errors)} error(s))."
                        ),
                        level="error" if errors else "info",
                        logs=logs,
                    )

                controller.start(
                    kind="wizz_direct_sidebar",
                    label="Scraping Wizz Air locally",
                    worker_fn=_wizz_sidebar_worker,
                    initial_phase="Launching local Chromium...",
                )
                st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader(":material/neurology: ML model (LightGBM)")
    if active_section == "ml_model":
        with st.sidebar:
            _render_sidebar_task_banner()
    push_after = st.sidebar.checkbox(
        "Push trained model to Modal",
        value=False,
        key="chk_push_model_modal",
        disabled=is_busy,
    )
    if st.sidebar.button(
        "Train quantile predictor",
        icon=":material/model_training:",
        width="stretch",
        key="btn_train_model",
        disabled=is_busy,
    ):
        def _train_worker(ctx: TaskContext) -> TaskResult:
            ctx.report_progress("Training LightGBM quantile predictor...", None)
            analytics = FlightAnalytics(repo.db_path)
            predictor = PricePredictor(settings.models_dir)
            metrics = predictor.train(analytics)
            msg = (
                f"Trained on {metrics['training_rows']} snapshots. "
                f"Metrics: {metrics['metrics']}"
            )
            if push_after and not ctx.is_cancelled():
                ctx.report_progress("Uploading trained model to Modal Cloud...", 0.9)
                remote = sync_client.push_model()
                msg += f" Uploaded model to Modal: {remote}"
            return TaskResult(message=msg, level="success")

        controller.start(
            kind="train_model",
            label="Training LightGBM quantile model",
            worker_fn=_train_worker,
            initial_phase="Loading historical snapshots...",
        )
        st.rerun()

    st.sidebar.divider()
    stats = repo.get_stats()
    st.sidebar.metric("Tracked routes (active)", f"{stats['active_routes']} / {stats['routes']}")
    st.sidebar.metric("Tracked flights", stats["flights"])
    st.sidebar.metric("Price snapshots", stats["snapshots"])
    st.sidebar.caption(f"Data as of `{_get_last_refresh_label()}`")


def _render_signals_tab(
    settings: Settings,
    repo: FlightRepository,
    analytics: FlightAnalytics,
    predictor: PricePredictor,
) -> None:
    routes = repo.list_routes()
    predictions = predictor.predict_flights(analytics=analytics, routes=routes)

    if not predictions:
        hint = (
            "No flight snapshots found yet. Add a route in the **Tracked routes** tab and run "
            "`uv run flytracker scrape --force`."
        )
        if settings.enable_direct_scraping:
            hint += " You can also run a **Local Wizz Air scrape**."
        st.info(hint, title="Waiting for price snapshots")
        return

    buy_cnt = sum(1 for p in predictions if p.action == SignalAction.BUY_NOW)
    watch_cnt = sum(1 for p in predictions if p.action == SignalAction.WATCH)
    wait_cnt = sum(1 for p in predictions if p.action == SignalAction.WAIT)
    model_src = predictions[0].model_source

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Buy now", buy_cnt)
    c2.metric("Watch", watch_cnt)
    c3.metric("Wait", wait_cnt)
    c4.metric("Active engine", model_src.upper())

    df = pd.DataFrame(
        [
            {
                "Action": p.action.value,
                "Route": f"{p.origin_iata} -> {p.destination_iata}",
                "Flight": p.flight_number,
                "Departure (UTC)": p.departure_dt.strftime("%Y-%m-%d %H:%M"),
                "Days left": round(p.hours_before_departure / 24.0, 1),
                "Price": p.current_price,
                "WDC price": p.wdc_price,
                "Currency": p.currency,
                "Seats left": p.remaining_seats,
                "Pred P10": p.predicted_q10,
                "Pred P50": p.predicted_q50,
                "Confidence": f"{p.confidence * 100:.0f}%",
                "Reason": p.reason,
            }
            for p in predictions
        ]
    )
    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        alt="Flight buy and wait price signals table",
    )


def _build_round_trip_price_matrix_figure(
    matrix_df: pd.DataFrame,
    *,
    origin: str,
    dest: str,
    currency: str,
    layout_mode: str = "Outbound date × Stay length",
) -> go.Figure:
    """Build a readable, categorical tile heatmap for round-trip total fares."""
    df = matrix_df.copy()
    df["out_dt"] = pd.to_datetime(df["outbound_date"])
    df["ret_dt"] = pd.to_datetime(df["return_date"])
    df["out_iso"] = df["out_dt"].dt.strftime("%Y-%m-%d")
    df["ret_iso"] = df["ret_dt"].dt.strftime("%Y-%m-%d")
    multi_year = (
        df["out_dt"].dt.year.nunique() > 1 or df["ret_dt"].dt.year.nunique() > 1
    )
    label_fmt = "%b %d '%y (%a)" if multi_year else "%b %d (%a)"
    df["out_label"] = df["out_dt"].dt.strftime(label_fmt)
    df["ret_label"] = df["ret_dt"].dt.strftime(label_fmt)
    df["stay_label"] = df["stay_days"].map(lambda d: f"{int(d)} days" if int(d) != 1 else "1 day")

    min_price = float(df["total_price"].min())
    df["cell_text"] = df["total_price"].map(
        lambda v: f"★ {v:.0f}" if float(v) <= min_price + 1e-6 else f"{v:.0f}"
    )
    df["hover"] = (
        "<b>Total: "
        + df["total_price"].map(lambda v: f"{v:.0f}")
        + " "
        + df["currency"]
        + "</b> ("
        + df["stay_days"].astype(str)
        + "d stay)<br>"
        + f"Outbound ({origin} -> {dest}): "
        + df["out_label"]
        + " — "
        + df["outbound_flight_number"]
        + " ("
        + df["outbound_price"].map(lambda v: f"{v:.0f}")
        + " "
        + df["currency"]
        + ")<br>"
        + f"Return ({dest} -> {origin}): "
        + df["ret_label"]
        + " — "
        + df["return_flight_number"]
        + " ("
        + df["return_price"].map(lambda v: f"{v:.0f}")
        + " "
        + df["currency"]
        + ")"
    )

    out_order = (
        df[["out_iso", "out_label"]]
        .drop_duplicates()
        .sort_values("out_iso")["out_label"]
        .tolist()
    )

    if layout_mode == "Outbound date × Stay length":
        row_order = (
            df[["stay_days", "stay_label"]]
            .drop_duplicates()
            .sort_values("stay_days")["stay_label"]
            .tolist()
        )
        idx_col = "stay_label"
        y_title = "Journey length"
    else:
        row_order = (
            df[["ret_iso", "ret_label"]]
            .drop_duplicates()
            .sort_values("ret_iso")["ret_label"]
            .tolist()
        )
        idx_col = "ret_label"
        y_title = f"Return date ({dest} -> {origin})"

    price_piv = (
        df.pivot(index=idx_col, columns="out_label", values="total_price")
        .reindex(index=row_order, columns=out_order)
    )
    text_piv = (
        df.pivot(index=idx_col, columns="out_label", values="cell_text")
        .reindex(index=row_order, columns=out_order)
        .fillna("")
    )
    hover_piv = (
        df.pivot(index=idx_col, columns="out_label", values="hover")
        .reindex(index=row_order, columns=out_order)
        .fillna("")
    )

    n_rows, n_cols = price_piv.shape
    show_labels = n_cols <= 24 and n_rows <= 16
    font_size = 12 if n_cols <= 14 else 10

    colorscale = [
        [0.0, "#1b7837"],
        [0.25, "#5aae61"],
        [0.50, "#e6f5d0"],
        [0.75, "#fdae61"],
        [1.0, "#d73027"],
    ]

    heatmap_kwargs: dict[str, Any] = {
        "z": price_piv.values,
        "x": list(price_piv.columns),
        "y": list(price_piv.index),
        "customdata": hover_piv.values,
        "hovertemplate": "%{customdata}<extra></extra>",
        "hoverongaps": False,
        "colorscale": colorscale,
        "xgap": 3,
        "ygap": 3,
        "colorbar": {"title": f"Total ({currency})", "thickness": 14},
    }
    if show_labels:
        heatmap_kwargs["text"] = text_piv.values
        heatmap_kwargs["texttemplate"] = "%{text}"
        heatmap_kwargs["textfont"] = {"size": font_size}

    fig = go.Figure(data=go.Heatmap(**heatmap_kwargs))
    chart_height = max(250, min(620, 125 + n_rows * 44))
    fig.update_layout(
        xaxis={
            "title": f"Outbound date ({origin} -> {dest})",
            "type": "category",
            "tickangle": -40 if n_cols > 8 else 0,
            "showgrid": False,
            "side": "bottom",
        },
        yaxis={
            "title": y_title,
            "type": "category",
            "autorange": "reversed",
            "showgrid": False,
        },
        plot_bgcolor="rgba(0,0,0,0)",
        height=chart_height,
        margin={"l": 20, "r": 20, "t": 15, "b": 40},
    )
    return fig


def _render_round_trips_tab(
    settings: Settings,
    repo: FlightRepository,
    analytics: FlightAnalytics,
    predictor: PricePredictor,
) -> None:
    st.subheader("Best round-trip options")
    st.caption(
        "Finds the lowest-price outbound + return combinations whose entire journey fits inside "
        "your selected period and matches your desired stay length range."
    )

    rt_routes = [r for r in repo.list_routes() if r.is_round_trip]
    corridors = analytics.get_bidirectional_corridors()

    source_mode = st.segmented_control(
        "Search source",
        options=["Tracked round-trip route", "Custom search"],
        default="Tracked round-trip route" if rt_routes else "Custom search",
        key="rt_search_source",
    )

    selected_route: RouteConfig | None = None
    origin = "WAW"
    dest = "TFS"
    currency: str | None = settings.default_currency
    default_from = date.today() + timedelta(days=7)
    default_to = date.today() + timedelta(days=45)
    default_min_stay = 5
    default_max_stay = 10
    target_price: float | None = None
    allowed_airlines: list[str] | None = None

    if source_mode == "Tracked round-trip route" and rt_routes:
        route_map = {
            f"#{r.id}: {r.route_label} ({r.date_from} to {r.date_to}, stay {r.stay_range_label})": r
            for r in rt_routes
        }
        chosen_label = st.selectbox(
            "Select tracked round-trip route",
            list(route_map.keys()),
            key="rt_route_select",
        )
        selected_route = route_map[chosen_label]
        origin = selected_route.origin_iata
        dest = selected_route.destination_iata
        currency = selected_route.currency
        default_from = selected_route.date_from
        default_to = selected_route.date_to
        default_min_stay = selected_route.min_stay_days or 1
        default_max_stay = selected_route.max_stay_days or default_min_stay
        target_price = selected_route.target_max_price
        allowed_airlines = resolve_airline_codes(selected_route.airline, settings.airline_codes)
    else:
        if source_mode == "Tracked round-trip route" and not rt_routes:
            st.info(
                "No round-trip routes are configured yet. Add one in **Tracked routes** or search "
                "across any bidirectional corridor collected in your database below."
            )
        if not corridors.empty:
            corridor_map = {
                f"{row['origin_iata']} <-> {row['destination_iata']} ({row['currency']}) — "
                f"{int(row['outbound_flights'])} out / {int(row['return_flights'])} ret flights": row
                for _, row in corridors.iterrows()
            }
            chosen_corridor = st.selectbox(
                "Detected bidirectional corridor",
                list(corridor_map.keys()),
                key="rt_corridor_select",
            )
            crow = corridor_map[chosen_corridor]
            origin = str(crow["origin_iata"])
            dest = str(crow["destination_iata"])
            currency = str(crow["currency"])
            default_from = pd.to_datetime(crow["min_date"]).date()
            default_to = pd.to_datetime(crow["max_date"]).date()
        else:
            st.info(
                "No flights in both directions have been collected yet. Add a **Round-trip** route "
                "in **Tracked routes** and run a scrape to discover best round-trip options.",
                title="Waiting for outbound and return snapshots",
            )
            return

    period_days = max(1, (default_to - default_from).days)
    slider_max = max(30, default_max_stay, min(period_days, 120))
    clamped_min = min(default_min_stay, slider_max)
    clamped_max = min(max(default_max_stay, clamped_min), slider_max)

    c1, c2, c3, c4 = st.columns(4)
    d_from = c1.date_input(
        "Period start",
        value=default_from,
        key=f"rt_date_from_{origin}_{dest}_{default_from}",
    )
    d_to = c2.date_input(
        "Period end",
        value=max(default_to, d_from),
        key=f"rt_date_to_{origin}_{dest}_{default_to}",
    )
    sort_label = c3.selectbox(
        "Sort options by",
        options=["Lowest total price", "Lowest price per day", "Earliest departure"],
        key="rt_sort_by",
    )
    max_results = int(
        c4.number_input(
            "Max options",
            min_value=5,
            max_value=200,
            value=25,
            step=5,
            key="rt_top_n",
        )
    )

    stay_min, stay_max = st.slider(
        "Journey length (days)",
        min_value=0,
        max_value=slider_max,
        value=(clamped_min, clamped_max),
        key=f"rt_stay_slider_{origin}_{dest}_{clamped_min}_{clamped_max}",
        help="Calendar days between outbound departure and return departure (e.g. Jan 10 to Jan 17 = 7 days).",
    )

    sort_map = {
        "Lowest total price": "total_price",
        "Lowest price per day": "price_per_day",
        "Earliest departure": "departure",
    }
    sort_key = sort_map[sort_label]

    coverage = analytics.get_round_trip_leg_coverage(
        origin_iata=origin,
        destination_iata=dest,
        date_from=d_from,
        date_to=d_to,
        currency=currency,
        allowed_airlines=allowed_airlines,
    )
    out_span = (
        f"{coverage['outbound_min_date']} to {coverage['outbound_max_date']}"
        if coverage["outbound_count"] > 0
        else "none"
    )
    ret_span = (
        f"{coverage['return_min_date']} to {coverage['return_max_date']}"
        if coverage["return_count"] > 0
        else "none"
    )
    coverage_line = (
        f"Collected flights in window ({d_from} to {d_to}): "
        f"**{origin} -> {dest}** `{coverage['outbound_count']}` ({out_span}) · "
        f"**{dest} -> {origin}** `{coverage['return_count']}` ({ret_span})"
    )
    ret_max = coverage["return_max_date"]
    if ret_max is not None and (d_to - ret_max).days >= 4:
        coverage_line += (
            f" — *no return flights returned by provider after {ret_max} yet "
            f"(cached providers like Travelpayouts populate further dates as users search them; "
            f"use `serpapi` or local `fast_flights` for full live schedules).*"
        )
    st.caption(coverage_line)

    all_options = evaluate_round_trip_options(
        analytics=analytics,
        predictor=predictor,
        origin_iata=origin,
        destination_iata=dest,
        date_from=d_from,
        date_to=d_to,
        min_stay_days=int(stay_min),
        max_stay_days=int(stay_max),
        currency=currency,
        target_max_price=target_price,
        allowed_airlines=allowed_airlines,
        upcoming_only=False,
        sort_by=sort_key,
    )

    if not all_options:
        st.info(
            f"No matching round-trip combinations found for **{origin} <-> {dest}** between "
            f"**{d_from}** and **{d_to}** with a stay of **{stay_min}–{stay_max} days**. "
            "Try widening the period or stay range, or scrape both directions first.",
            title="No matching round-trip options",
        )
        return

    cheapest = min(all_options, key=lambda o: o.total_price)
    buy_cnt = sum(1 for o in all_options if o.action == SignalAction.BUY_NOW)
    displayed = all_options[:max_results]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best total price", f"{cheapest.total_price:.0f} {cheapest.currency}")
    m2.metric(
        "Best trip dates",
        f"{cheapest.outbound_departure_dt.strftime('%b %d')} - "
        f"{cheapest.return_departure_dt.strftime('%b %d')} ({cheapest.stay_days}d)",
    )
    m3.metric("Matching options", len(all_options))
    m4.metric("Buy now options", buy_cnt)

    table_df = pd.DataFrame(
        [
            {
                "Rank": opt.rank,
                "Action": opt.action.value,
                "Outbound": f"{opt.outbound_departure_dt.strftime('%Y-%m-%d %H:%M')} ({opt.outbound_flight_number})",
                "Out fare": opt.outbound_price,
                "Return": f"{opt.return_departure_dt.strftime('%Y-%m-%d %H:%M')} ({opt.return_flight_number})",
                "Ret fare": opt.return_price,
                "Stay (days)": opt.stay_days,
                "Total": opt.total_price,
                "WDC total": opt.total_wdc_price,
                "Currency": opt.currency,
                "Price / day": opt.price_per_day,
                "Pred P10 / P50": (
                    f"{opt.predicted_total_q10:.0f} / {opt.predicted_total_q50:.0f}"
                    if opt.predicted_total_q10 is not None and opt.predicted_total_q50 is not None
                    else "-"
                ),
                "Reason": opt.reason,
            }
            for opt in displayed
        ]
    )
    st.dataframe(
        table_df,
        width="stretch",
        hide_index=True,
        alt="Ranked best round-trip ticket options table",
    )

    st.subheader("Round-trip price matrix")
    matrix_df = analytics.get_round_trip_price_matrix(
        origin_iata=origin,
        destination_iata=dest,
        date_from=d_from,
        date_to=d_to,
        min_stay_days=int(stay_min),
        max_stay_days=int(stay_max),
        currency=currency,
        allowed_airlines=allowed_airlines,
        upcoming_only=False,
    )
    if matrix_df.empty:
        st.info("Not enough pairs to render the round-trip price matrix.")
    else:
        matrix_view = st.segmented_control(
            "Matrix layout",
            options=["Outbound date × Stay length", "Outbound × Return date"],
            default="Outbound date × Stay length",
            key="rt_matrix_layout_mode",
            help="Compact stay-length rows avoid empty diagonal space across longer date periods.",
        )
        st.caption(
            f"Green = lowest total fare (`★` marks cheapest option at **{cheapest.total_price:.0f} "
            f"{cheapest.currency}**). Hover any tile for flight numbers, return date, and leg fares."
        )
        fig_heat = _build_round_trip_price_matrix_figure(
            matrix_df,
            origin=origin,
            dest=dest,
            currency=cheapest.currency,
            layout_mode=matrix_view or "Outbound date × Stay length",
        )
        st.plotly_chart(
            fig_heat,
            width="stretch",
            alt="Tile heatmap of total round-trip prices by outbound date and stay length",
        )

    st.subheader("Combined round-trip price history")
    pair_options = {
        f"#{opt.rank}: {opt.outbound_departure_dt.strftime('%Y-%m-%d')} -> "
        f"{opt.return_departure_dt.strftime('%Y-%m-%d')} ({opt.stay_days}d) — "
        f"{opt.total_price:.0f} {opt.currency}": opt
        for opt in displayed
    }
    chosen_pair_label = st.selectbox(
        "Inspect option trajectory",
        list(pair_options.keys()),
        key="rt_pair_history_select",
    )
    chosen_opt = pair_options[chosen_pair_label]
    pair_hist = analytics.get_round_trip_pair_history(
        chosen_opt.outbound_flight_id,
        chosen_opt.return_flight_id,
    )
    if pair_hist.empty:
        st.info("Collect multiple snapshots over time to see this trip's combined price trend.")
    else:
        fig_pair = go.Figure()
        fig_pair.add_trace(
            go.Scatter(
                x=pair_hist["scraped_at"],
                y=pair_hist["total_price"],
                mode="lines+markers",
                name="Total round-trip",
                line={"width": 3},
            )
        )
        fig_pair.add_trace(
            go.Scatter(
                x=pair_hist["scraped_at"],
                y=pair_hist["outbound_price"],
                mode="lines",
                name=f"Outbound ({chosen_opt.outbound_flight_number})",
                line={"dash": "dash", "width": 1.8},
            )
        )
        fig_pair.add_trace(
            go.Scatter(
                x=pair_hist["scraped_at"],
                y=pair_hist["return_price"],
                mode="lines",
                name=f"Return ({chosen_opt.return_flight_number})",
                line={"dash": "dot", "width": 1.8},
            )
        )
        if pair_hist["total_wdc_price"].notna().any():
            fig_pair.add_trace(
                go.Scatter(
                    x=pair_hist["scraped_at"],
                    y=pair_hist["total_wdc_price"],
                    mode="lines+markers",
                    name="Total WDC",
                    line={"dash": "dashdot", "width": 2},
                )
            )
        fig_pair.update_layout(
            xaxis_title="Observed at (UTC)",
            yaxis_title=f"Price ({chosen_opt.currency})",
            height=370,
            margin={"l": 20, "r": 20, "t": 20, "b": 20},
        )
        st.plotly_chart(
            fig_pair,
            width="stretch",
            alt="Combined round-trip and per-leg historical price trajectory",
        )


def _render_charts_tab(
    repo: FlightRepository,
    analytics: FlightAnalytics,
) -> None:
    latest = repo.get_latest_flight_snapshots(upcoming_only=False)
    if not latest:
        st.info(
            "Collect snapshots first to visualize flight price trajectories and booking curves."
        )
        return

    latest_df = pd.DataFrame(latest)
    latest_df["route_label"] = latest_df["origin_iata"] + " -> " + latest_df["destination_iata"]
    selected_route = st.selectbox(
        "Select route",
        sorted(latest_df["route_label"].unique()),
        key="charts_route_select",
    )
    origin, dest = [p.strip() for p in selected_route.split("->")]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Single flight price trajectory")
        route_flights = latest_df[latest_df["route_label"] == selected_route]
        flight_options = {
            f"{row['flight_number']} ({str(row['departure_dt'])[:16]}) — {row['regular_price']:.0f} {row['currency']}": int(
                row["flight_id"]
            )
            for _, row in route_flights.iterrows()
        }
        chosen_label = st.selectbox(
            "Select flight",
            list(flight_options.keys()),
            key="charts_flight_select",
        )
        flight_id = flight_options[chosen_label]
        hist = analytics.get_flight_history(flight_id)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=hist["scraped_at"],
                y=hist["regular_price"],
                mode="lines+markers",
                name="Regular fare",
                line={"width": 2.5},
                customdata=hist[["source_provider", "remaining_seats"]],
                hovertemplate=(
                    "Time: %{x}<br>Regular: %{y:.2f}<br>"
                    "Provider: %{customdata[0]}<br>Seats: %{customdata[1]}<extra></extra>"
                ),
            )
        )
        if hist["wdc_price"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=hist["scraped_at"],
                    y=hist["wdc_price"],
                    mode="lines+markers",
                    name="Wizz Discount Club",
                    line={"dash": "dot", "width": 2},
                )
            )
        fig.update_layout(
            xaxis_title="Observed at (UTC)",
            yaxis_title=f"Price ({hist['currency'].iloc[0]})",
            height=420,
            margin={"l": 20, "r": 20, "t": 30, "b": 20},
        )
        st.plotly_chart(
            fig,
            width="stretch",
            alt="Price trajectory chart for selected flight",
        )

    with col2:
        st.subheader("2D booking curve (price vs. days before departure)")
        curve = analytics.get_booking_curve(origin, dest)
        if curve.empty:
            st.info("Not enough observations for a route booking curve yet.")
        else:
            fig_curve = go.Figure()
            fig_curve.add_trace(
                go.Scatter(
                    x=curve["days_before_departure"],
                    y=curve["p90_price"],
                    mode="lines",
                    line={"width": 0},
                    showlegend=False,
                    name="P90",
                )
            )
            fig_curve.add_trace(
                go.Scatter(
                    x=curve["days_before_departure"],
                    y=curve["p10_price"],
                    mode="lines",
                    fill="tonexty",
                    fillcolor="rgba(66, 133, 244, 0.18)",
                    line={"width": 0},
                    name="P10-P90 band",
                )
            )
            fig_curve.add_trace(
                go.Scatter(
                    x=curve["days_before_departure"],
                    y=curve["median_price"],
                    mode="lines+markers",
                    name="Median price",
                    line={"width": 2.5},
                )
            )
            fig_curve.update_layout(
                xaxis_title="Days before departure (countdown)",
                yaxis_title="Fare",
                xaxis={"autorange": "reversed"},
                height=420,
                margin={"l": 20, "r": 20, "t": 30, "b": 20},
            )
            st.plotly_chart(
                fig_curve,
                width="stretch",
                alt="Route booking curve showing P10, median, and P90 prices",
            )


def _render_local_wizz_tab(
    settings: Settings,
    repo: FlightRepository,
    *,
    is_busy: bool = False,
) -> None:
    st.subheader("Local Wizz Air direct scrape")
    engine_mode = st.segmented_control(
        "Local browser engine",
        options=["LLM + Playwright MCP (semi-auto)", "Direct Playwright API"],
        default="LLM + Playwright MCP (semi-auto)",
        key="local_wizz_engine_mode",
        disabled=is_busy,
    )

    routes = repo.list_routes()
    mode = st.segmented_control(
        "Target source",
        options=["Tracked route", "Custom route"],
        default="Tracked route" if routes else "Custom route",
        key="local_wizz_target_mode",
        disabled=is_busy,
    )

    default_origin = "WAW"
    default_dest = "TFS"
    default_currency = settings.default_currency
    default_from = date.today() + timedelta(days=14)
    default_to = date.today() + timedelta(days=17)

    if mode == "Tracked route" and routes:
        route_map = {
            f"#{r.id}: {r.route_label} ({r.date_from} to {r.date_to}"
            f"{', ' + r.stay_range_label if r.is_round_trip else ''})": r
            for r in routes
        }
        chosen_route_label = st.selectbox(
            "Choose tracked route",
            list(route_map.keys()),
            key="local_wizz_tracked_route_select",
            disabled=is_busy,
        )
        selected = route_map[chosen_route_label]
        default_origin = selected.origin_iata
        default_dest = selected.destination_iata
        default_currency = selected.currency
        default_from = max(selected.date_from, date.today())
        # Cap default window to 5 days so local browser scraping stays quick & polite
        default_to = min(selected.date_to, default_from + timedelta(days=4))
    elif mode == "Tracked route" and not routes:
        st.info("No tracked routes exist yet; configure a custom route below.")

    if engine_mode == "LLM + Playwright MCP (semi-auto)":
        st.caption(
            "Uses **LiteLLM** (defaulting to OpenAI) + **`@playwright/mcp`** to browse Wizz Air "
            "with LLM-chosen pacing. If a verification prompt or manual click is needed, the agent "
            "pauses so you can click in Chromium and press **Resume agent**."
        )
        missing = _missing_llm_mcp_requirements(settings)
        if missing:
            st.warning(
                f"Missing local dependencies: {', '.join(missing)}. Install with:\n\n"
                "```bash\n"
                "uv sync --extra local-ui --extra browser --extra llm-mcp --extra dev\n"
                "```",
                title="LLM + Playwright MCP extras required",
            )

        with st.form("local_wizz_mcp_llm_form"):
            c1, c2, c3 = st.columns(3)
            origin = c1.text_input("Origin IATA", value=default_origin, max_chars=3, disabled=is_busy)
            dest = c2.text_input("Destination IATA", value=default_dest, max_chars=3, disabled=is_busy)
            currency = c3.text_input("Currency", value=default_currency, max_chars=3, disabled=is_busy)

            c4, c5, c6 = st.columns(3)
            d_from = c4.date_input("Date from", value=default_from, disabled=is_busy)
            d_to = c5.date_input("Date to", value=max(default_to, default_from), disabled=is_busy)
            max_steps = c6.number_input(
                "Safety step limit",
                min_value=5,
                max_value=100,
                value=settings.llm_mcp_max_steps,
                step=5,
                disabled=is_busy,
            )

            c7, c8 = st.columns(2)
            llm_model = c7.text_input(
                "LLM model (LiteLLM)",
                value=settings.llm_model,
                disabled=is_busy,
                help="e.g. gpt-4o-mini, gemini/gemini-2.5-flash, anthropic/claude-3-5-haiku-latest, ollama/qwen2.5:14b",
            )
            api_key_override = c8.text_input(
                "API key override (optional)",
                value="",
                type="password",
                placeholder="Uses OPENAI_API_KEY / LLM_API_KEY from .env",
                disabled=is_busy,
            )

            visible_browser = st.checkbox(
                "Show Chromium browser window (required for manual pause/click)",
                value=True,
                key="form_mcp_visible_browser",
                disabled=is_busy,
            )
            start_mcp = st.form_submit_button(
                "Start LLM + Playwright MCP scrape",
                type="primary",
                icon=":material/smart_toy:",
                disabled=is_busy,
            )

        if start_mcp:
            try:
                target_route = RouteConfig(
                    airline="WIZZ",
                    origin_iata=origin,
                    destination_iata=dest,
                    date_from=d_from,
                    date_to=d_to,
                    currency=currency,
                    provider_override=ProviderMode.WIZZ_LLM_MCP,
                )
            except ValueError as exc:
                st.error(f"Invalid route parameters: {exc}")
                return

            run_settings = settings.model_copy(
                update={
                    "browser_headless": not visible_browser,
                    "llm_model": llm_model.strip() or settings.llm_model,
                    "llm_api_key": api_key_override.strip() or settings.llm_api_key,
                    "llm_mcp_max_steps": int(max_steps),
                }
            )
            controller = McpRunController()
            st.session_state["mcp_run_controller"] = controller
            controller.start(settings=run_settings, db_path=repo.db_path, route=target_route)
            st.rerun()

        _render_mcp_live_status()
        return

    st.caption(
        "Runs directly from your home PC's IP using Playwright to capture regular fares, "
        "**Wizz Discount Club (`wdc_price`)**, and **remaining seats** at the current fare bucket."
    )
    if not _is_playwright_installed():
        st.warning(
            "Playwright is not installed in this local environment yet. Run:\n\n"
            "```bash\n"
            "uv sync --extra local-ui --extra browser --extra dev\n"
            "uv run playwright install chromium\n"
            "```",
            title="Browser extras required for local Wizz Air scraping",
        )

    with st.form("local_wizz_scrape_form"):
        c1, c2, c3 = st.columns(3)
        origin = c1.text_input("Origin IATA", value=default_origin, max_chars=3, disabled=is_busy)
        dest = c2.text_input("Destination IATA", value=default_dest, max_chars=3, disabled=is_busy)
        currency = c3.text_input("Currency", value=default_currency, max_chars=3, disabled=is_busy)

        c4, c5, c6 = st.columns(3)
        d_from = c4.date_input("Date from", value=default_from, disabled=is_busy)
        d_to = c5.date_input("Date to", value=max(default_to, default_from), disabled=is_busy)
        api_ver = c6.text_input(
            "Wizz API version override (optional)",
            value=settings.wizz_api_version or "",
            placeholder="Auto-discover",
            disabled=is_busy,
        )

        visible_browser = st.checkbox(
            "Show Chromium browser window (recommended on PC)",
            value=True,
            key="form_wizz_visible_browser",
            disabled=is_busy,
        )
        run_local = st.form_submit_button(
            "Run local Wizz Air direct scrape",
            type="primary",
            icon=":material/language:",
            disabled=is_busy,
        )

    if run_local:
        try:
            target_route = RouteConfig(
                airline="WIZZ",
                origin_iata=origin,
                destination_iata=dest,
                date_from=d_from,
                date_to=d_to,
                currency=currency,
                provider_override=ProviderMode.WIZZ_DIRECT,
            )
        except ValueError as exc:
            st.error(f"Invalid route parameters: {exc}")
            return

        controller = _get_bg_controller()

        def _wizz_tab_worker(ctx: TaskContext) -> TaskResult:
            quotes, inserted, errors, logs = _execute_local_wizz_scrape(
                settings=settings,
                repo=repo,
                routes=[target_route],
                headless=not visible_browser,
                api_version_override=api_ver or None,
                task_ctx=ctx,
            )
            if ctx.is_cancelled():
                return TaskResult(
                    message=f"Stopped local Wizz Air scrape. Saved {inserted} snapshot(s).",
                    level="warning",
                    logs=logs,
                    extra={"quotes": quotes},
                )
            if quotes:
                return TaskResult(
                    message=(
                        f"Collected {len(quotes)} Wizz Air quote(s) and saved {inserted} "
                        f"snapshot(s) to `{repo.db_path}`."
                    ),
                    level="warning" if errors else "success",
                    logs=logs,
                    extra={"quotes": quotes},
                )
            return TaskResult(
                message=(
                    f"Completed with {len(errors)} error(s)."
                    if errors
                    else "No direct Wizz Air flights were returned for the selected date range."
                ),
                level="error" if errors else "info",
                logs=logs,
                extra={"quotes": []},
            )

        controller.start(
            kind="wizz_direct_tab",
            label=f"Scraping Wizz Air ({target_route.origin_iata} -> {target_route.destination_iata})",
            worker_fn=_wizz_tab_worker,
            initial_phase="Launching local Chromium...",
        )
        st.rerun()

    last_quotes: list[FlightQuote] = st.session_state.get("last_local_wizz_quotes", [])
    if last_quotes:
        results_df = pd.DataFrame(
            [
                {
                    "Flight": q.flight_number,
                    "Route": f"{q.origin_iata} -> {q.destination_iata}",
                    "Departure (UTC)": q.departure_dt.strftime("%Y-%m-%d %H:%M"),
                    "Regular price": q.regular_price,
                    "WDC price": q.wdc_price,
                    "Currency": q.currency,
                    "Seats left": q.remaining_seats,
                    "Promo": q.is_promo_active,
                }
                for q in last_quotes
            ]
        )
        st.dataframe(
            results_df,
            width="stretch",
            hide_index=True,
            alt="Collected Wizz Air direct flight quotes",
        )

    last_logs: list[str] = st.session_state.get("last_local_wizz_logs", [])
    if last_logs:
        with st.expander("Last local Wizz Air scrape logs", expanded=False):
            st.code("\n".join(last_logs), language="text")


def _init_route_wizard(
    settings: Settings,
    *,
    mode: str,
    existing: RouteConfig | None = None,
) -> None:
    """Initialize session state for the 3-step Add / Edit route wizard."""
    st.session_state["routes_view"] = mode
    st.session_state["route_wizard_step"] = 1
    st.session_state.pop("confirm_delete_route_id", None)

    if existing is not None:
        assert existing.id is not None
        st.session_state["editing_route_id"] = existing.id
        st.session_state["route_wizard_draft"] = {
            "trip_type": "Round-trip" if existing.is_round_trip else "One-way",
            "origin_iata": existing.origin_iata,
            "destination_iata": existing.destination_iata,
            "airline": existing.airline,
            "currency": existing.currency,
            "date_from": existing.date_from,
            "date_to": existing.date_to,
            "min_stay_days": existing.min_stay_days if existing.min_stay_days is not None else 7,
            "max_stay_days": existing.max_stay_days if existing.max_stay_days is not None else 10,
            "target_max_price": float(existing.target_max_price or 0.0),
            "provider_override": (
                existing.provider_override.value if existing.provider_override else "(Use default)"
            ),
            "is_active": existing.is_active,
            "reset_schedule": True,
            "sync_modal": False,
        }
    else:
        st.session_state.pop("editing_route_id", None)
        st.session_state["route_wizard_draft"] = {
            "trip_type": "Round-trip",
            "origin_iata": "WAW",
            "destination_iata": "LTN",
            "airline": "WIZZ",
            "currency": settings.default_currency,
            "date_from": date.today() + timedelta(days=14),
            "date_to": date.today() + timedelta(days=44),
            "min_stay_days": 7,
            "max_stay_days": 10,
            "target_max_price": 0.0,
            "provider_override": "(Use default)",
            "is_active": True,
            "reset_schedule": True,
            "sync_modal": False,
        }


def _close_route_wizard() -> None:
    """Reset wizard state and return to the simple Tracked routes list."""
    st.session_state["routes_view"] = "list"
    st.session_state.pop("route_wizard_step", None)
    st.session_state.pop("route_wizard_draft", None)
    st.session_state.pop("editing_route_id", None)


def _render_route_wizard(
    settings: Settings,
    repo: FlightRepository,
    *,
    mode: str,
    existing: RouteConfig | None = None,
    is_busy: bool = False,
) -> None:
    """Focused 3-step wizard for adding or editing a tracked route."""
    if "route_wizard_draft" not in st.session_state:
        _init_route_wizard(settings, mode=mode, existing=existing)

    draft: dict[str, Any] = st.session_state["route_wizard_draft"]
    step = int(st.session_state.get("route_wizard_step", 1))
    is_edit = mode == "edit" and existing is not None
    rid = existing.id if existing is not None else None
    key_prefix = f"wiz_edit_{rid}" if is_edit else "wiz_add"

    # Wizard header & back button
    with st.container(
        horizontal=True,
        vertical_alignment="center",
        horizontal_alignment="distribute",
    ):
        with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
            if st.button(
                "Cancel",
                icon=":material/arrow_back:",
                key="btn_wizard_cancel",
                disabled=is_busy,
            ):
                _close_route_wizard()
                st.rerun()
            if is_edit and existing is not None:
                st.subheader(
                    f"Edit route #{rid} · {existing.route_label}",
                    icon=":material/edit:",
                )
            else:
                st.subheader("Add new route", icon=":material/add_circle:")
        st.caption(f"Step {step} of 3")

    # Step progress bar & step pills
    st.progress(step / 3.0)
    step_labels = [
        (1, "1. Route & trip"),
        (2, "2. Dates & stay"),
        (3, "3. Target & save"),
    ]
    with st.container(horizontal=True, gap="small"):
        for num, label in step_labels:
            if num < step:
                st.badge(label, icon=":material/check:", color="green")
            elif num == step:
                st.badge(label, color="blue")
            else:
                st.badge(label, color="gray")

    with st.container(border=True):
        # --- STEP 1: Route & trip type ---
        if step == 1:
            st.markdown("#### Choose corridor and trip type")
            st.caption("Define the airports, airline group, currency, and whether to track return legs.")

            trip_choice = st.segmented_control(
                "Trip type",
                options=["Round-trip", "One-way"],
                default=draft["trip_type"],
                key=f"{key_prefix}_trip_type",
                disabled=is_busy,
            )
            effective_trip = trip_choice or draft["trip_type"]

            c1, c2 = st.columns(2)
            origin_val = c1.text_input(
                "Origin IATA",
                value=draft["origin_iata"],
                max_chars=3,
                placeholder="e.g. WAW",
                key=f"{key_prefix}_origin",
                disabled=is_busy,
            )
            dest_val = c2.text_input(
                "Destination IATA",
                value=draft["destination_iata"],
                max_chars=3,
                placeholder="e.g. TFS",
                key=f"{key_prefix}_dest",
                disabled=is_busy,
            )

            c3, c4 = st.columns(2)
            airline_val = c3.text_input(
                "Airline (WIZZ or IATA)",
                value=draft["airline"],
                key=f"{key_prefix}_airline",
                disabled=is_busy,
            )
            currency_val = c4.text_input(
                "Currency",
                value=draft["currency"],
                max_chars=3,
                key=f"{key_prefix}_currency",
                disabled=is_busy,
            )

            with st.container(horizontal=True, horizontal_alignment="right"):
                if st.button(
                    "Next: Dates & stay",
                    type="primary",
                    icon=":material/arrow_forward:",
                    key="btn_wizard_next_1",
                    disabled=is_busy,
                ):
                    orig_clean = origin_val.strip().upper()
                    dest_clean = dest_val.strip().upper()
                    curr_clean = currency_val.strip().upper()
                    air_clean = airline_val.strip().upper()
                    if len(orig_clean) != 3 or len(dest_clean) != 3:
                        st.error("Origin and destination must be 3-letter IATA airport codes.")
                    elif orig_clean == dest_clean:
                        st.error("Origin and destination airports must be different.")
                    elif len(curr_clean) != 3:
                        st.error("Currency must be a 3-letter ISO code (e.g. PLN, EUR).")
                    elif not air_clean:
                        st.error("Airline code cannot be empty (e.g. WIZZ or W6).")
                    else:
                        draft["trip_type"] = effective_trip
                        draft["origin_iata"] = orig_clean
                        draft["destination_iata"] = dest_clean
                        draft["airline"] = air_clean
                        draft["currency"] = curr_clean
                        st.session_state["route_wizard_step"] = 2
                        st.rerun()

        # --- STEP 2: Dates & journey duration ---
        elif step == 2:
            is_rt = draft["trip_type"] != "One-way"
            arrow = "<->" if is_rt else "->"
            st.markdown("#### Set travel window and stay duration")
            st.caption(
                f"Configuring **{draft['origin_iata']} {arrow} {draft['destination_iata']}** "
                f"({draft['trip_type']}, {draft['airline']}, {draft['currency']})."
            )

            d1, d2 = st.columns(2)
            d_from_val = d1.date_input(
                "Period start",
                value=draft["date_from"],
                key=f"{key_prefix}_date_from",
                disabled=is_busy,
            )
            d_to_val = d2.date_input(
                "Period end",
                value=max(draft["date_to"], d_from_val),
                key=f"{key_prefix}_date_to",
                disabled=is_busy,
            )

            min_stay_val = int(draft["min_stay_days"])
            max_stay_val = int(draft["max_stay_days"])
            if is_rt:
                s1, s2 = st.columns(2)
                min_stay_val = int(
                    s1.number_input(
                        "Min journey days",
                        min_value=0,
                        max_value=365,
                        value=min_stay_val,
                        step=1,
                        key=f"{key_prefix}_min_stay",
                        disabled=is_busy,
                        help="Minimum calendar days between outbound and return departure.",
                    )
                )
                max_stay_val = int(
                    s2.number_input(
                        "Max journey days",
                        min_value=0,
                        max_value=365,
                        value=max(max_stay_val, min_stay_val),
                        step=1,
                        key=f"{key_prefix}_max_stay",
                        disabled=is_busy,
                        help="Maximum calendar days between outbound and return departure.",
                    )
                )
                if d_to_val >= d_from_val and (d_to_val - d_from_val).days >= min_stay_val:
                    out_end = d_to_val - timedelta(days=min_stay_val)
                    ret_start = d_from_val + timedelta(days=min_stay_val)
                    st.caption(
                        f"Whole journey fits inside `{d_from_val}` → `{d_to_val}`: "
                        f"outbound `{d_from_val}`–`{out_end}`, return `{ret_start}`–`{d_to_val}`."
                    )

            with st.container(horizontal=True, horizontal_alignment="distribute"):
                if st.button(
                    "Back",
                    icon=":material/arrow_back:",
                    key="btn_wizard_back_2",
                    disabled=is_busy,
                ):
                    draft["date_from"] = d_from_val
                    draft["date_to"] = d_to_val
                    draft["min_stay_days"] = min_stay_val
                    draft["max_stay_days"] = max_stay_val
                    st.session_state["route_wizard_step"] = 1
                    st.rerun()

                if st.button(
                    "Next: Target & save",
                    type="primary",
                    icon=":material/arrow_forward:",
                    key="btn_wizard_next_2",
                    disabled=is_busy,
                ):
                    if d_to_val < d_from_val:
                        st.error("Period end must be on or after period start.")
                    elif is_rt and max_stay_val < min_stay_val:
                        st.error("Max journey days must be greater than or equal to min journey days.")
                    elif is_rt and (d_to_val - d_from_val).days < min_stay_val:
                        st.error(
                            f"Date range ({(d_to_val - d_from_val).days} days) is shorter than "
                            f"min journey days ({min_stay_val} days)."
                        )
                    else:
                        draft["date_from"] = d_from_val
                        draft["date_to"] = d_to_val
                        draft["min_stay_days"] = min_stay_val
                        draft["max_stay_days"] = max_stay_val
                        st.session_state["route_wizard_step"] = 3
                        st.rerun()

        # --- STEP 3: Target price, provider, sync & save ---
        else:
            is_rt = draft["trip_type"] != "One-way"
            arrow = "<->" if is_rt else "->"
            stay_summary = (
                f" · {draft['min_stay_days']}–{draft['max_stay_days']}d stay"
                if is_rt and draft["min_stay_days"] != draft["max_stay_days"]
                else f" · {draft['min_stay_days']}d stay"
                if is_rt
                else ""
            )

            st.markdown("#### Alerts, data source, and confirmation")
            with st.container(border=True):
                st.markdown(
                    f"**{draft['origin_iata']} {arrow} {draft['destination_iata']}** "
                    f"({draft['trip_type']}{stay_summary})"
                )
                st.caption(
                    f"{draft['airline']} · `{draft['date_from']}` → `{draft['date_to']}` · "
                    f"Currency: `{draft['currency']}`"
                )

            provider_options = [
                "(Use default)",
                *[m.value for m in settings.available_providers],
            ]
            current_prov = draft["provider_override"]
            prov_idx = (
                provider_options.index(current_prov) if current_prov in provider_options else 0
            )

            p1, p2 = st.columns(2)
            target_label = (
                "Target max total price (0 = none)"
                if is_rt
                else "Target max fare (0 = none)"
            )
            target_val = p1.number_input(
                target_label,
                min_value=0.0,
                value=float(draft["target_max_price"]),
                step=10.0,
                key=f"{key_prefix}_target",
                disabled=is_busy,
            )
            provider_val = p2.selectbox(
                "Provider override",
                options=provider_options,
                index=prov_idx,
                key=f"{key_prefix}_provider",
                disabled=is_busy,
            )

            with st.container(horizontal=True):
                if is_edit:
                    active_val = st.toggle(
                        "Route active",
                        value=bool(draft["is_active"]),
                        key=f"{key_prefix}_active",
                        disabled=is_busy,
                    )
                    reset_sched_val = st.toggle(
                        "Scrape immediately",
                        value=bool(draft["reset_schedule"]),
                        key=f"{key_prefix}_reset_sched",
                        disabled=is_busy,
                    )
                else:
                    active_val = True
                    reset_sched_val = True

                sync_modal_val = st.toggle(
                    "Sync to Modal Cloud",
                    value=bool(draft["sync_modal"]),
                    key=f"{key_prefix}_sync_modal",
                    disabled=is_busy,
                )

            with st.container(horizontal=True, horizontal_alignment="distribute"):
                if st.button(
                    "Back",
                    icon=":material/arrow_back:",
                    key="btn_wizard_back_3",
                    disabled=is_busy,
                ):
                    draft["target_max_price"] = target_val
                    draft["provider_override"] = provider_val
                    draft["is_active"] = active_val
                    draft["reset_schedule"] = reset_sched_val
                    draft["sync_modal"] = sync_modal_val
                    st.session_state["route_wizard_step"] = 2
                    st.rerun()

                save_label = "Save changes" if is_edit else "Save route"
                if st.button(
                    save_label,
                    type="primary",
                    icon=":material/check:",
                    key="btn_wizard_save",
                    disabled=is_busy,
                ):
                    try:
                        cfg = RouteConfig(
                            airline=draft["airline"],
                            origin_iata=draft["origin_iata"],
                            destination_iata=draft["destination_iata"],
                            date_from=draft["date_from"],
                            date_to=draft["date_to"],
                            currency=draft["currency"],
                            provider_override=(
                                None
                                if provider_val == "(Use default)"
                                else ProviderMode(provider_val)
                            ),
                            target_max_price=target_val if target_val > 0 else None,
                            trip_type=TripType.ROUND_TRIP if is_rt else TripType.ONE_WAY,
                            min_stay_days=int(draft["min_stay_days"]) if is_rt else None,
                            max_stay_days=int(draft["max_stay_days"]) if is_rt else None,
                            is_active=active_val,
                        )
                        if is_edit and rid is not None:
                            saved = repo.update_route(
                                rid,
                                cfg,
                                reset_schedule=reset_sched_val,
                            )
                            stay_msg = (
                                f" (stay {saved.stay_range_label})" if saved.is_round_trip else ""
                            )
                            msg = f"Updated route #{saved.id}: {saved.route_label}{stay_msg}."
                            if sync_modal_val:
                                ModalSyncClient(settings).update_route(
                                    rid,
                                    saved,
                                    reset_schedule=reset_sched_val,
                                )
                                msg += " Synced to Modal Cloud."
                        else:
                            saved = repo.add_or_update_route(cfg)
                            stay_msg = (
                                f" (stay {saved.stay_range_label})" if saved.is_round_trip else ""
                            )
                            msg = f"Saved route #{saved.id}: {saved.route_label}{stay_msg}."
                            if sync_modal_val:
                                ModalSyncClient(settings).push_route(saved)
                                msg += " Pushed to Modal Cloud."

                        _close_route_wizard()
                        _mark_data_refreshed()
                        st.session_state["routes_flash"] = ("success", msg)
                        st.rerun()
                    except (ValueError, SyncError, OSError) as exc:
                        st.error(f"Could not save route: {exc}")


def _render_routes_tab(
    settings: Settings,
    repo: FlightRepository,
    *,
    is_busy: bool = False,
) -> None:
    view = st.session_state.get("routes_view", "list")
    routes = repo.list_routes()

    if view == "add":
        _render_route_wizard(settings, repo, mode="add", is_busy=is_busy)
        return

    if view == "edit":
        editing_id = st.session_state.get("editing_route_id")
        target = next((r for r in routes if r.id == editing_id), None)
        if target is not None:
            _render_route_wizard(settings, repo, mode="edit", existing=target, is_busy=is_busy)
            return
        _close_route_wizard()

    # --- Main screen: simple Tracked routes list ---
    active_count = sum(1 for r in routes if r.is_active)
    paused_count = len(routes) - active_count

    with st.container(
        horizontal=True,
        vertical_alignment="center",
        horizontal_alignment="distribute",
    ):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.subheader("Tracked routes", icon=":material/alt_route:")
            if routes:
                st.badge(f"{active_count} active", color="green")
                if paused_count > 0:
                    st.badge(f"{paused_count} paused", color="orange")

        if st.button(
            "Add route",
            type="primary",
            icon=":material/add:",
            key="btn_open_add_route",
            disabled=is_busy,
        ):
            _init_route_wizard(settings, mode="add")
            st.rerun()

    if is_busy:
        st.caption(
            ":material/lock: Route changes and database reset are temporarily locked "
            "while sync/scrape is in progress to keep data consistent."
        )

    flash = st.session_state.pop("routes_flash", None)
    if flash:
        level, message = flash
        if level == "success":
            st.success(message, icon=":material/check_circle:")
        elif level == "warning":
            st.warning(message, icon=":material/warning:")
        else:
            st.info(message, icon=":material/info:")

    if not routes:
        with st.container(border=True):
            st.markdown("#### :material/flight_takeoff: No routes tracked yet")
            st.caption(
                "Click **Add route** above to launch the 3-step setup wizard."
            )
    else:
        for r in routes:
            assert r.id is not None
            rid = r.id
            with st.container(border=True):
                with st.container(
                    horizontal=True,
                    vertical_alignment="center",
                    horizontal_alignment="distribute",
                ):
                    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                        st.markdown(f"**{r.route_label}**")
                        st.badge(
                            "Active" if r.is_active else "Paused",
                            color="green" if r.is_active else "orange",
                        )
                        st.badge(
                            f"Round-trip · {r.stay_range_label}" if r.is_round_trip else "One-way",
                            color="blue" if r.is_round_trip else "gray",
                        )

                    with st.container(horizontal=True, gap="small"):
                        if st.button(
                            "Edit",
                            icon=":material/edit:",
                            key=f"btn_edit_route_{rid}",
                            disabled=is_busy,
                        ):
                            _init_route_wizard(settings, mode="edit", existing=r)
                            st.rerun()

                        toggle_label = "Pause" if r.is_active else "Resume"
                        toggle_icon = (
                            ":material/pause_circle:" if r.is_active else ":material/play_circle:"
                        )
                        if st.button(
                            toggle_label,
                            icon=toggle_icon,
                            key=f"btn_toggle_route_{rid}",
                            disabled=is_busy,
                        ):
                            new_state = not r.is_active
                            repo.set_route_active(rid, new_state)
                            verb = "Resumed" if new_state else "Paused"
                            st.session_state["routes_flash"] = (
                                "success",
                                f"{verb} route #{rid} ({r.route_label}).",
                            )
                            st.rerun()

                        if st.button(
                            "Delete",
                            icon=":material/delete:",
                            key=f"btn_delete_route_{rid}",
                            disabled=is_busy,
                        ):
                            st.session_state["confirm_delete_route_id"] = rid

                target_str = (
                    f"Target ≤ {r.target_max_price:.0f} {r.currency}"
                    if r.target_max_price
                    else "No price target"
                )
                provider_str = (
                    r.provider_override.value
                    if r.provider_override
                    else f"default ({settings.default_provider.value})"
                )
                last_str = (
                    r.last_scraped_at.strftime("%Y-%m-%d %H:%M UTC")
                    if r.last_scraped_at
                    else "Never"
                )
                st.caption(
                    f"#{rid} · {r.airline} · `{r.date_from}` → `{r.date_to}` · "
                    f"{target_str} · Provider: `{provider_str}` · Last scraped: {last_str}"
                )

                if st.session_state.get("confirm_delete_route_id") == rid:
                    st.warning(
                        f"Delete route **#{rid}** (`{r.route_label}`)? Future scrapes will stop; "
                        "already collected flight history and snapshots are kept.",
                        title="Confirm route deletion",
                        icon=":material/warning:",
                    )
                    sync_del_modal = st.toggle(
                        "Also delete from Modal Cloud",
                        value=False,
                        key=f"chk_delete_route_modal_{rid}",
                        disabled=is_busy,
                    )
                    with st.container(horizontal=True):
                        if st.button(
                            "Confirm delete",
                            type="primary",
                            icon=":material/delete_forever:",
                            key=f"btn_confirm_delete_route_{rid}",
                            disabled=is_busy,
                        ):
                            try:
                                repo.delete_route(rid)
                                msg = f"Deleted route #{rid} ({r.route_label})."
                                if sync_del_modal:
                                    ModalSyncClient(settings).delete_route(rid)
                                    msg += " Deleted from Modal Cloud."
                                st.session_state.pop("confirm_delete_route_id", None)
                                st.session_state["routes_flash"] = ("success", msg)
                                st.rerun()
                            except (SyncError, OSError) as exc:
                                st.error(f"Could not delete route: {exc}")
                        if st.button(
                            "Cancel",
                            key=f"btn_cancel_delete_route_{rid}",
                            disabled=is_busy,
                        ):
                            st.session_state.pop("confirm_delete_route_id", None)
                            st.rerun()

    st.space("small")

    with st.expander("Danger zone · Reset database", icon=":material/warning:", expanded=False):
        stats = repo.get_stats()
        with st.container(horizontal=True, gap="small"):
            st.badge(f"{stats['routes']} routes", color="gray")
            st.badge(f"{stats['flights']} flights", color="gray")
            st.badge(f"{stats['snapshots']} snapshots", color="gray")
            st.badge(f"{stats['alerts'] + stats['round_trip_alerts']} alerts", color="gray")
        st.caption(f"Local SQLite file: `{repo.db_path}`")

        with st.container(horizontal=True):
            keep_routes_on_reset = st.toggle(
                "Keep configured routes",
                value=False,
                key="chk_reset_db_keep_routes",
                disabled=is_busy,
                help="Clear only collected flights, price snapshots, and alert history.",
            )
            sync_reset_modal = st.toggle(
                "Also reset on Modal Cloud",
                value=False,
                key="chk_reset_db_sync_modal",
                disabled=is_busy,
            )

        if st.button(
            "Reset database",
            icon=":material/restart_alt:",
            key="btn_reset_db",
            disabled=is_busy,
        ):
            st.session_state["confirm_reset_db"] = True

        if st.session_state.get("confirm_reset_db"):
            scope_desc = (
                "all flights, price snapshots, and alert history (keeping configured routes)"
                if keep_routes_on_reset
                else "ALL tracked routes, flights, price snapshots, and alert history"
            )
            target_desc = "local SQLite and Modal Cloud" if sync_reset_modal else "local SQLite"
            st.warning(
                f"This will permanently delete **{scope_desc}** from **{target_desc}**. "
                "This action cannot be undone.",
                title="Confirm database reset",
                icon=":material/warning:",
            )
            with st.container(horizontal=True):
                if st.button(
                    "Confirm database reset",
                    type="primary",
                    icon=":material/delete_forever:",
                    key="btn_confirm_reset_db",
                    disabled=is_busy,
                ):
                    try:
                        removed = repo.reset_database(keep_routes=keep_routes_on_reset)
                        msg = (
                            f"Database reset complete — removed {removed['routes']} route(s), "
                            f"{removed['flights']} flight(s), and {removed['snapshots']} snapshot(s)."
                        )
                        if sync_reset_modal:
                            ModalSyncClient(settings).reset_database(
                                keep_routes=keep_routes_on_reset
                            )
                            msg += " Modal Cloud database reset too."
                        st.session_state.pop("confirm_reset_db", None)
                        st.session_state.pop("confirm_delete_route_id", None)
                        _close_route_wizard()
                        _mark_data_refreshed()
                        st.session_state["routes_flash"] = ("success", msg)
                        st.rerun()
                    except (SyncError, OSError) as exc:
                        st.error(f"Could not reset database: {exc}")
                if st.button("Cancel", key="btn_cancel_reset_db", disabled=is_busy):
                    st.session_state.pop("confirm_reset_db", None)
                    st.rerun()


def _render_providers_tab(analytics: FlightAnalytics) -> None:
    st.subheader("Provider telemetry and coverage")
    comp = analytics.get_provider_comparison()
    if comp.empty:
        st.info("No provider telemetry available yet.")
    else:
        st.dataframe(
            comp,
            width="stretch",
            hide_index=True,
            alt="Flight provider snapshot coverage table",
        )


def main() -> None:
    settings = get_settings()
    repo = FlightRepository(settings.db_path)
    analytics = FlightAnalytics(repo.db_path)
    predictor = PricePredictor(settings.models_dir)

    is_busy = _is_any_task_active()
    _render_sidebar(settings, repo, is_busy=is_busy)

    _render_task_flash()
    if is_busy:
        st.caption(
            ":material/sync: Background task running — you can keep exploring saved data below. "
            "Views refresh automatically when the task finishes."
        )

    if settings.enable_direct_scraping:
        tab_rt, tab_signals, tab_charts, tab_local_wizz, tab_routes, tab_providers = st.tabs(
            [
                ":material/sync_alt: Best round trips",
                ":material/target: Buy / wait signals",
                ":material/show_chart: Trajectories & curves",
                ":material/language: Local Wizz Air scrape",
                ":material/alt_route: Tracked routes",
                ":material/hub: Providers",
            ]
        )
        with tab_rt:
            _render_round_trips_tab(settings, repo, analytics, predictor)
        with tab_signals:
            _render_signals_tab(settings, repo, analytics, predictor)
        with tab_charts:
            _render_charts_tab(repo, analytics)
        with tab_local_wizz:
            _render_local_wizz_tab(settings, repo, is_busy=is_busy)
        with tab_routes:
            _render_routes_tab(settings, repo, is_busy=is_busy)
        with tab_providers:
            _render_providers_tab(analytics)
    else:
        tab_rt, tab_signals, tab_charts, tab_routes, tab_providers = st.tabs(
            [
                ":material/sync_alt: Best round trips",
                ":material/target: Buy / wait signals",
                ":material/show_chart: Trajectories & curves",
                ":material/alt_route: Tracked routes",
                ":material/hub: Providers",
            ]
        )
        with tab_rt:
            _render_round_trips_tab(settings, repo, analytics, predictor)
        with tab_signals:
            _render_signals_tab(settings, repo, analytics, predictor)
        with tab_charts:
            _render_charts_tab(repo, analytics)
        with tab_routes:
            _render_routes_tab(settings, repo, is_busy=is_busy)
        with tab_providers:
            _render_providers_tab(analytics)


if __name__ == "__main__":
    main()
