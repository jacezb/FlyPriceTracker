"""Unified Typer CLI for local scraping, ML training, Modal sync, and dashboard launch."""

from __future__ import annotations

import asyncio
import math
import random
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from flytracker.cloud.runner import run_collection_cycle
from flytracker.config import ProviderMode, get_settings
from flytracker.db.analytics import FlightAnalytics
from flytracker.db.repository import FlightRepository
from flytracker.ml.predictor import PricePredictor
from flytracker.ml.round_trip import evaluate_round_trip_options
from flytracker.models.domain import FlightQuote, RouteConfig, SignalAction, TripType, utc_now
from flytracker.sync.modal_sync import ModalSyncClient, SyncError

app = typer.Typer(
    name="flytracker",
    help="FlyPriceTracker: Hybrid Modal.com + Local PC flight price tracker & predictor.",
    no_args_is_help=True,
)
route_app = typer.Typer(help="Manage tracked flight routes.")
sync_app = typer.Typer(help="Synchronize database, routes, and models with Modal.com.")
app.add_typer(route_app, name="route")
app.add_typer(sync_app, name="sync")

console = Console()


@route_app.command("add")
def route_add(
    origin: str = typer.Argument(..., help="Origin airport IATA code (e.g. WAW)"),
    destination: str = typer.Argument(..., help="Destination airport IATA code (e.g. LTN)"),
    date_from: str = typer.Argument(..., help="Start of travel period (YYYY-MM-DD)"),
    date_to: str = typer.Argument(..., help="End of travel period (YYYY-MM-DD)"),
    airline: str = typer.Option("WIZZ", "--airline", "-a", help="Airline group or IATA code"),
    currency: str = typer.Option("PLN", "--currency", "-c", help="Currency code"),
    target: float | None = typer.Option(
        None,
        "--target",
        "-t",
        help="Target max fare for BUY alert (total round-trip budget when --round-trip)",
    ),
    round_trip: bool = typer.Option(
        False,
        "--round-trip/--one-way",
        "-r",
        help="Track both outbound and return tickets within the period",
    ),
    min_days: int | None = typer.Option(
        None,
        "--min-days",
        help="Minimum journey duration in days (implies --round-trip)",
    ),
    max_days: int | None = typer.Option(
        None,
        "--max-days",
        help="Maximum journey duration in days (implies --round-trip)",
    ),
    provider: ProviderMode | None = typer.Option(
        None,
        "--provider",
        "-p",
        help="Optional per-route provider override (travelpayouts, serpapi, kiwi, fast_flights, ...)",
    ),
    push_modal: bool = typer.Option(False, "--push-modal", help="Also push route to Modal Cloud"),
) -> None:
    """Add or update a monitored flight route (one-way or round-trip)."""
    settings = get_settings()
    repo = FlightRepository(settings.db_path)

    is_rt = round_trip or min_days is not None or max_days is not None
    if is_rt and min_days is None and max_days is None:
        console.print(
            "[red]Error:[/red] Round-trip routes require --min-days and/or --max-days "
            "(e.g. --round-trip --min-days 7 --max-days 10)."
        )
        raise typer.Exit(code=1)

    try:
        route = RouteConfig(
            airline=airline,
            origin_iata=origin,
            destination_iata=destination,
            date_from=date.fromisoformat(date_from),
            date_to=date.fromisoformat(date_to),
            currency=currency,
            provider_override=provider,
            target_max_price=target,
            trip_type=TripType.ROUND_TRIP if is_rt else TripType.ONE_WAY,
            min_stay_days=min_days if is_rt else None,
            max_stay_days=max_days if is_rt else None,
        )
    except ValueError as exc:
        console.print(f"[red]Invalid route configuration:[/red] {exc}")
        raise typer.Exit(code=1)

    saved = repo.add_or_update_route(route)
    stay_note = f", stay {saved.stay_range_label}" if saved.is_round_trip else ""
    console.print(
        f"[green]Saved route #{saved.id}:[/green] {saved.airline} "
        f"{saved.route_label} ({saved.date_from}..{saved.date_to}{stay_note})"
    )
    if push_modal:
        try:
            ModalSyncClient(settings).push_route(saved)
            console.print("[cyan]Synced route to Modal Cloud Volume.[/cyan]")
        except SyncError as exc:
            console.print(f"[red]Modal sync failed:[/red] {exc}")
            raise typer.Exit(code=1)


@route_app.command("list")
def route_list() -> None:
    """List all configured routes."""
    settings = get_settings()
    repo = FlightRepository(settings.db_path)
    routes = repo.list_routes()
    table = Table(title="Tracked Routes")
    for col in ("ID", "Active", "Airline", "Route", "Trip", "Window", "Provider", "Target", "Next Due"):
        table.add_column(col)
    for r in routes:
        trip_desc = f"Round-trip ({r.stay_range_label})" if r.is_round_trip else "One-way"
        table.add_row(
            str(r.id),
            "YES" if r.is_active else "NO",
            r.airline,
            r.route_label,
            trip_desc,
            f"{r.date_from}..{r.date_to}",
            r.provider_override.value if r.provider_override else f"default({settings.default_provider.value})",
            f"{r.target_max_price:.0f} {r.currency}" if r.target_max_price else "-",
            r.next_scrape_at.strftime("%Y-%m-%d %H:%M") if r.next_scrape_at else "NOW",
        )
    console.print(table)


@app.command("scrape")
def scrape(
    force: bool = typer.Option(False, "--force", "-f", help="Scrape all active routes ignoring schedule"),
    provider: ProviderMode | None = typer.Option(
        None,
        "--provider",
        "-p",
        help="Override configured provider for this run",
    ),
    visible: bool = typer.Option(
        False,
        "--visible",
        help="Show browser window locally (enables interactive pause/resume for wizz_llm_mcp)",
    ),
    no_alerts: bool = typer.Option(False, "--no-alerts", help="Disable outbound notifications"),
    push_modal: bool = typer.Option(
        False,
        "--push-modal",
        help="Push and merge newly collected local snapshots into Modal Cloud after scraping",
    ),
) -> None:
    """Run one collection, prediction, and alerting cycle locally."""
    settings = get_settings()
    if visible:
        settings = settings.model_copy(update={"browser_headless": False})
    repo = FlightRepository(settings.db_path)

    if provider == ProviderMode.WIZZ_LLM_MCP:
        if not settings.enable_direct_scraping:
            console.print(
                "[red]Error:[/red] Provider 'wizz_llm_mcp' requires ENABLE_DIRECT_SCRAPING=true in .env."
            )
            raise typer.Exit(code=1)

        from flytracker.providers.wizzair_mcp_llm import WizzAirMcpLlmProvider

        routes = repo.list_routes(active_only=True) if force else repo.get_due_routes()
        if not routes:
            console.print("[yellow]No routes due for scraping.[/yellow]")
            return

        async def _cli_pause(reason: str) -> bool:
            console.print(f"\n[bold yellow]MANUAL ACTION NEEDED:[/bold yellow] {reason}")
            ans = await asyncio.to_thread(
                input, "Complete action in Chromium, then press Enter to resume (or 'q' to abort): "
            )
            return ans.strip().lower() != "q"

        mcp_provider = WizzAirMcpLlmProvider(
            settings=settings,
            log_callback=console.print,
            human_pause_callback=None if settings.browser_headless else _cli_pause,
        )
        total_inserted = 0
        for route in routes:
            for leg in route.scrape_legs():
                quotes = asyncio.run(mcp_provider.fetch_quotes(leg))
                inserted, _ = repo.insert_quotes(quotes)
                total_inserted += inserted
        console.print(
            f"[bold green]LLM + Playwright MCP Complete[/bold green] | "
            f"Routes: {len(routes)} | Snapshots: {total_inserted}"
        )
        return

    summary = asyncio.run(
        run_collection_cycle(
            repository=repo,
            settings=settings,
            force_all=force,
            provider_override=provider,
            send_alerts=not no_alerts,
            inter_route_jitter_seconds=(0.5, 2.0),
        )
    )
    console.print(
        f"[bold green]Scrape Complete[/bold green] | Routes: {summary.routes_checked} | "
        f"Quotes: {summary.quotes_collected} | Snapshots: {summary.snapshots_inserted} | "
        f"Alerts: {summary.alerts_sent} | Providers: {summary.provider_usage}"
    )
    for err in summary.errors:
        console.print(f"[red]Error:[/red] {err}")

    if push_modal and summary.snapshots_inserted > 0:
        try:
            pushed = ModalSyncClient(settings).push_merge_db()
            console.print(
                f"[cyan]Pushed & merged local snapshots to Modal Cloud[/cyan] "
                f"(+{pushed['flights']} flights, +{pushed['snapshots']} snapshots)."
            )
        except SyncError as exc:
            console.print(f"[red]Modal push-merge failed:[/red] {exc}")
            raise typer.Exit(code=1)


@app.command("predict")
def predict() -> None:
    """Compute and display current Buy/Wait signals for tracked flights."""
    settings = get_settings()
    repo = FlightRepository(settings.db_path)
    analytics = FlightAnalytics(repo.db_path)
    predictor = PricePredictor(settings.models_dir)
    preds = predictor.predict_flights(analytics=analytics, routes=repo.list_routes())

    if not preds:
        console.print("[yellow]No flight snapshots available yet.[/yellow]")
        return

    table = Table(title=f"Flight Price Signals ({preds[0].model_source})")
    for col in ("Action", "Flight", "Route", "Departure", "Price", "WDC", "Seats", "P10/P50", "Reason"):
        table.add_column(col)

    for p in preds:
        style = (
            "bold green"
            if p.action == SignalAction.BUY_NOW
            else "yellow"
            if p.action == SignalAction.WATCH
            else "cyan"
        )
        q_str = (
            f"{p.predicted_q10:.0f}/{p.predicted_q50:.0f}"
            if p.predicted_q10 is not None and p.predicted_q50 is not None
            else "-"
        )
        table.add_row(
            f"[{style}]{p.action.value}[/{style}]",
            p.flight_number,
            f"{p.origin_iata}->{p.destination_iata}",
            p.departure_dt.strftime("%Y-%m-%d %H:%M"),
            f"{p.current_price:.0f} {p.currency}",
            f"{p.wdc_price:.0f}" if p.wdc_price is not None else "-",
            str(p.remaining_seats) if p.remaining_seats is not None else "-",
            q_str,
            p.reason,
        )
    console.print(table)


@app.command("trips")
def trips(
    origin: str | None = typer.Option(None, "--origin", "-o", help="Ad-hoc origin IATA code"),
    destination: str | None = typer.Option(None, "--dest", "-d", help="Ad-hoc destination IATA code"),
    date_from: str | None = typer.Option(None, "--from", help="Period start date (YYYY-MM-DD)"),
    date_to: str | None = typer.Option(None, "--to", help="Period end date (YYYY-MM-DD)"),
    min_days: int | None = typer.Option(None, "--min-days", help="Minimum journey length in days"),
    max_days: int | None = typer.Option(None, "--max-days", help="Maximum journey length in days"),
    currency: str | None = typer.Option(None, "--currency", "-c", help="Currency filter"),
    sort_by: str = typer.Option(
        "total_price",
        "--sort-by",
        help="Sort order: total_price, price_per_day, or departure",
    ),
    top: int = typer.Option(15, "--top", "-n", help="Max ranked options to display per route"),
) -> None:
    """Detect and rank the best round-trip ticket combinations matching journey duration bounds."""
    settings = get_settings()
    repo = FlightRepository(settings.db_path)
    analytics = FlightAnalytics(repo.db_path)
    predictor = PricePredictor(settings.models_dir)

    def _print_trip_table(title: str, options) -> None:
        table = Table(title=title)
        for col in (
            "#",
            "Action",
            "Outbound",
            "Out Fare",
            "Return",
            "Ret Fare",
            "Stay",
            "Total",
            "WDC",
            "Per Day",
            "Reason",
        ):
            table.add_column(col)
        for opt in options:
            style = (
                "bold green"
                if opt.action == SignalAction.BUY_NOW
                else "yellow"
                if opt.action == SignalAction.WATCH
                else "cyan"
            )
            table.add_row(
                str(opt.rank),
                f"[{style}]{opt.action.value}[/{style}]",
                f"{opt.outbound_flight_number} ({opt.outbound_departure_dt.strftime('%Y-%m-%d %H:%M')})",
                f"{opt.outbound_price:.0f} {opt.currency}",
                f"{opt.return_flight_number} ({opt.return_departure_dt.strftime('%Y-%m-%d %H:%M')})",
                f"{opt.return_price:.0f} {opt.currency}",
                f"{opt.stay_days}d",
                f"[bold]{opt.total_price:.0f} {opt.currency}[/bold]",
                f"{opt.total_wdc_price:.0f}" if opt.total_wdc_price is not None else "-",
                f"{opt.price_per_day:.0f}",
                opt.reason,
            )
        console.print(table)

    if origin or destination:
        if not (origin and destination and date_from and date_to):
            console.print(
                "[red]Error:[/red] Ad-hoc search requires --origin, --dest, --from, --to, and --min-days/--max-days."
            )
            raise typer.Exit(code=1)
        eff_min = min_days if min_days is not None else max_days
        eff_max = max_days if max_days is not None else min_days
        if eff_min is None or eff_max is None:
            console.print("[red]Error:[/red] Provide --min-days and/or --max-days.")
            raise typer.Exit(code=1)
        options = evaluate_round_trip_options(
            analytics=analytics,
            predictor=predictor,
            origin_iata=origin,
            destination_iata=destination,
            date_from=date.fromisoformat(date_from),
            date_to=date.fromisoformat(date_to),
            min_stay_days=eff_min,
            max_stay_days=eff_max,
            currency=currency,
            sort_by=sort_by,
            top_n=top,
        )
        if not options:
            console.print(
                f"[yellow]No matching round-trip options found for {origin.upper()} <-> {destination.upper()} "
                f"({date_from}..{date_to}, stay {eff_min}-{eff_max}d).[/yellow]"
            )
            return
        _print_trip_table(
            f"Best Round Trips: {origin.upper()} <-> {destination.upper()} ({date_from}..{date_to}, {eff_min}-{eff_max}d)",
            options,
        )
        return

    rt_routes = [r for r in repo.list_routes(active_only=True) if r.is_round_trip]
    if not rt_routes:
        console.print(
            "[yellow]No active round-trip routes configured yet.[/yellow]\n"
            "Add one with: [bold]uv run flytracker route add WAW TFS 2027-01-10 2027-02-27 "
            "--round-trip --min-days 7 --max-days 10[/bold]\n"
            "Or run an ad-hoc query over collected flights with --origin / --dest / --from / --to / --min-days / --max-days."
        )
        return

    found_any = False
    for route in rt_routes:
        options = evaluate_round_trip_options(
            analytics=analytics,
            predictor=predictor,
            route=route,
            min_stay_days=min_days,
            max_stay_days=max_days,
            default_airline_codes=settings.airline_codes,
            sort_by=sort_by,
            top_n=top,
        )
        if not options:
            console.print(
                f"[yellow]Route #{route.id} ({route.route_label}, {route.date_from}..{route.date_to}, "
                f"{route.stay_range_label}): no matching outbound + return pairs yet.[/yellow]"
            )
            continue
        found_any = True
        _print_trip_table(
            f"Route #{route.id}: {route.route_label} ({route.date_from}..{route.date_to}, stay {route.stay_range_label})",
            options,
        )
    if not found_any:
        console.print("[dim]Tip: run `uv run flytracker scrape --force` to collect both directions.[/dim]")


@app.command("train")
def train(
    push_modal: bool = typer.Option(False, "--push-modal", help="Upload trained model to Modal Volume"),
) -> None:
    """Train LightGBM quantile models (P10/P50/P90) on local SQLite/DuckDB history."""
    settings = get_settings()
    analytics = FlightAnalytics(settings.db_path)
    predictor = PricePredictor(settings.models_dir)
    try:
        result = predictor.train(analytics)
    except ValueError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(code=1)

    console.print(
        f"[green]Model trained[/green] on {result['training_rows']} rows -> {result['model_path']}\n"
        f"Validation pinball loss: {result['metrics']}"
    )
    if push_modal:
        try:
            remote = ModalSyncClient(settings).push_model()
            console.print(f"[cyan]Uploaded model to Modal Volume:[/cyan] {remote}")
        except SyncError as exc:
            console.print(f"[red]Model upload failed:[/red] {exc}")
            raise typer.Exit(code=1)


@sync_app.command("pull-db")
def sync_pull_db(
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Replace local DB completely instead of merging Modal snapshots into local data",
    ),
) -> None:
    """Download the latest SQLite database from Modal Volume and merge into local DB."""
    settings = get_settings()
    try:
        client = ModalSyncClient(settings)
        path = client.pull_db(overwrite=overwrite)
        if client.last_merge_stats is not None:
            st_map = client.last_merge_stats
            console.print(
                f"[green]Merged Modal DB into:[/green] {path} "
                f"(+{st_map['routes']} routes, +{st_map['flights']} flights, "
                f"+{st_map['snapshots']} snapshots; local data preserved)"
            )
        else:
            console.print(f"[green]Pulled database from Modal to:[/green] {path}")
    except SyncError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)


@sync_app.command("push-db")
def sync_push_db() -> None:
    """Push and merge local flights, snapshots, and routes into Modal Cloud Volume."""
    settings = get_settings()
    try:
        pushed = ModalSyncClient(settings).push_merge_db()
        console.print(
            f"[green]Pushed & merged local DB into Modal Cloud[/green] "
            f"(+{pushed['routes']} routes, +{pushed['flights']} flights, "
            f"+{pushed['snapshots']} snapshots)."
        )
    except SyncError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)


@sync_app.command("both")
def sync_both() -> None:
    """Run bidirectional merge sync between Local PC and Modal Cloud."""
    settings = get_settings()
    try:
        res = ModalSyncClient(settings).two_way_sync()
        pulled = res.get("pulled") or {"routes": 0, "flights": 0, "snapshots": 0}
        pushed = res.get("pushed") or {"routes": 0, "flights": 0, "snapshots": 0}
        console.print(
            f"[green]Two-way Modal sync complete[/green]\n"
            f"  Modal -> Local: +{pulled['routes']} routes, +{pulled['flights']} flights, +{pulled['snapshots']} snapshots\n"
            f"  Local -> Modal: +{pushed['routes']} routes, +{pushed['flights']} flights, +{pushed['snapshots']} snapshots"
        )
    except SyncError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)


@sync_app.command("push-model")
def sync_push_model() -> None:
    """Upload the locally trained LightGBM model to Modal Volume."""
    settings = get_settings()
    try:
        remote = ModalSyncClient(settings).push_model()
        console.print(f"[green]Uploaded model to Modal Volume:[/green] {remote}")
    except SyncError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)


@sync_app.command("remote-scrape")
def sync_remote_scrape(
    force: bool = typer.Option(True, "--force/--due-only"),
    provider: ProviderMode | None = typer.Option(None, "--provider", "-p"),
) -> None:
    """Trigger an immediate cloud scrape on Modal.com."""
    settings = get_settings()
    try:
        res = ModalSyncClient(settings).trigger_remote_scrape(
            force_all=force, provider_override=provider
        )
        console.print(f"[green]Modal scrape result:[/green] {res}")
    except SyncError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)


@app.command("deploy")
def deploy() -> None:
    """Deploy the 24/7 serverless collector to Modal.com."""
    modal_file = Path(__file__).resolve().parent / "cloud" / "modal_app.py"
    console.print(f"[cyan]Deploying {modal_file} to Modal.com...[/cyan]")
    proc = subprocess.run(["modal", "deploy", str(modal_file)], check=False)
    if proc.returncode != 0:
        raise typer.Exit(code=proc.returncode)


@app.command("ui")
def ui(
    sync: bool = typer.Option(False, "--sync", help="Pull latest DB from Modal before launching UI"),
) -> None:
    """Launch the on-demand local Streamlit + Plotly dashboard."""
    settings = get_settings()
    if sync:
        try:
            sync_client = ModalSyncClient(settings)
            sync_client.pull_db()
            if sync_client.last_merge_stats is not None:
                m = sync_client.last_merge_stats
                console.print(
                    f"[green]Merged latest DB from Modal[/green] "
                    f"(+{m['flights']} flights, +{m['snapshots']} snapshots; local data preserved)."
                )
            else:
                console.print("[green]Synced latest DB from Modal.[/green]")
        except SyncError as exc:
            console.print(f"[yellow]Continuing with local DB (Modal sync skipped: {exc})[/yellow]")

    app_path = Path(__file__).resolve().parent / "ui" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=False)


@app.command("seed-demo")
def seed_demo() -> None:
    """Populate realistic synthetic Wizz Air price trajectories for local testing & exploration."""
    settings = get_settings()
    repo = FlightRepository(settings.db_path)
    rng = random.Random(42)
    now = utc_now()

    route = repo.add_or_update_route(
        RouteConfig(
            airline="WIZZ",
            origin_iata="WAW",
            destination_iata="LTN",
            date_from=(now + timedelta(days=10)).date(),
            date_to=(now + timedelta(days=34)).date(),
            currency="PLN",
            target_max_price=360.0,
            trip_type=TripType.ROUND_TRIP,
            min_stay_days=3,
            max_stay_days=7,
        )
    )

    quotes: list[FlightQuote] = []
    # Seed outbound (WAW -> LTN) and return (LTN -> WAW) flights with 25 days of history each
    outbound_offsets = (12, 14, 16, 19, 22, 25)
    return_offsets = (15, 17, 19, 21, 24, 27, 29, 31)

    for leg_idx, (orig, dst, offsets, dep_hour, prefix) in enumerate(
        [
            ("WAW", "LTN", outbound_offsets, 6, "W6130"),
            ("LTN", "WAW", return_offsets, 19, "W6131"),
        ]
    ):
        for day_offset in offsets:
            dep_dt = datetime.combine(
                (now + timedelta(days=day_offset)).date(),
                datetime.min.time(),
                tzinfo=UTC,
            ) + timedelta(hours=dep_hour, minutes=20)
            arr_dt = dep_dt + timedelta(hours=2, minutes=40)
            flight_no = f"{prefix}{day_offset % 5 + 1}"

            # Simulate 25 historical observations over the past 25 days
            base_fare = (210.0 if leg_idx == 0 else 225.0) + (
                25.0 if dep_dt.weekday() >= 4 else -20.0
            )
            for obs in range(25, 0, -1):
                scraped_at = now - timedelta(days=obs)
                days_left = (dep_dt - scraped_at).total_seconds() / 86400.0
                # Classic LCC U-shaped booking curve: dip around 25-40 days, climb inside 14 days
                curve = (
                    0.80
                    if 20 <= days_left <= 45
                    else (1.0 + max(0.0, (18 - days_left) * 0.04))
                )
                wave = 1.0 + 0.08 * math.sin(obs * 0.6 + day_offset * 0.3)
                reg_price = round(max(79.0, base_fare * curve * wave + rng.uniform(-12, 12)), 2)
                is_direct = obs % 5 == 0
                wdc_price = round(max(49.0, reg_price - 45.0), 2) if is_direct else None
                seats = max(1, int(9 - max(0, (18 - days_left) * 0.5))) if is_direct else None

                quotes.append(
                    FlightQuote(
                        airline="W6",
                        flight_number=flight_no,
                        origin_iata=orig,
                        destination_iata=dst,
                        departure_dt=dep_dt,
                        arrival_dt=arr_dt,
                        regular_price=reg_price,
                        wdc_price=wdc_price,
                        currency="PLN",
                        remaining_seats=seats,
                        is_promo_active=(obs % 9 == 0),
                        source_provider=(
                            ProviderMode.WIZZ_DIRECT.value
                            if is_direct
                            else ProviderMode.TRAVELPAYOUTS.value
                        ),
                        scraped_at=scraped_at,
                    )
                )

    inserted, _ = repo.insert_quotes(quotes)
    console.print(
        f"[green]Seeded demo round-trip route #{route.id} ({route.route_label}, "
        f"stay {route.stay_range_label}) with {inserted} historical snapshots.[/green]\n"
        "Try: [bold]uv run flytracker trips[/bold], [bold]uv run flytracker train[/bold], "
        "[bold]uv run flytracker predict[/bold], or [bold]uv run flytracker ui[/bold]"
    )

