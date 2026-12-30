"""Headless AppTest UI tests for FlyPriceTracker Streamlit dashboard."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from streamlit.testing.v1 import AppTest

from flytracker.config import get_settings
from flytracker.db.repository import FlightRepository
from flytracker.models.domain import FlightQuote, RouteConfig, TripType


def test_dashboard_hides_all_direct_scraping_controls_when_disabled(
    tmp_path: Path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "ui_disabled.db"
    models_dir = tmp_path / "models"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    monkeypatch.setenv("ENABLE_DIRECT_SCRAPING", "false")
    get_settings.cache_clear()

    FlightRepository(db_path)

    app_file = Path(__file__).resolve().parent.parent / "src" / "flytracker" / "ui" / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=15).run()
    assert not at.exception

    # Sidebar local scrape button & toggle must not exist
    sidebar_btn_keys = [b.key for b in at.sidebar.button]
    assert "btn_sidebar_local_wizz" not in sidebar_btn_keys
    assert all(t.key != "sidebar_wizz_visible_browser" for t in at.sidebar.toggle)

    # Local Wizz Air scrape tab widgets must not exist
    assert not any(
        getattr(el, "key", None) == "local_wizz_target_mode" for el in at.main.children.values()
    )

    # Step through the 3-step Add route wizard to Step 3 and verify provider dropdown excludes direct scraping modes
    next(b for b in at.button if b.key == "btn_open_add_route").click().run()
    assert not at.exception
    next(b for b in at.button if b.key == "btn_wizard_next_1").click().run()
    assert not at.exception
    next(b for b in at.button if b.key == "btn_wizard_next_2").click().run()
    assert not at.exception

    provider_select = next(
        s for s in at.selectbox if s.label == "Provider override"
    )
    assert "wizz_direct" not in provider_select.options
    assert "wizz_llm_mcp" not in provider_select.options
    assert "hybrid" not in provider_select.options
    assert "travelpayouts" in provider_select.options
    get_settings.cache_clear()


def test_dashboard_renders_and_local_wizz_scrape_saves_quotes_when_enabled(
    tmp_path: Path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "ui_test.db"
    models_dir = tmp_path / "models"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    monkeypatch.setenv("ENABLE_DIRECT_SCRAPING", "true")
    get_settings.cache_clear()

    repo = FlightRepository(db_path)
    dep = datetime.now(UTC) + timedelta(days=15)
    repo.add_or_update_route(
        RouteConfig(
            airline="WIZZ",
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=dep.date(),
            date_to=dep.date() + timedelta(days=2),
            currency="PLN",
        )
    )

    async def _fake_fetch(self, route: RouteConfig) -> list[FlightQuote]:
        return [
            FlightQuote(
                airline="W6",
                flight_number="W61491",
                origin_iata=route.origin_iata,
                destination_iata=route.destination_iata,
                departure_dt=dep,
                arrival_dt=dep + timedelta(hours=5, minutes=45),
                regular_price=329.0,
                wdc_price=284.0,
                currency=route.currency,
                remaining_seats=3,
                source_provider="wizz_direct",
            )
        ]

    monkeypatch.setattr(
        "flytracker.providers.wizzair_direct.WizzAirDirectProvider.fetch_quotes",
        _fake_fetch,
    )

    app_file = Path(__file__).resolve().parent.parent / "src" / "flytracker" / "ui" / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=15).run()
    assert not at.exception

    # Trigger sidebar "Scrape active routes locally" button (runs in background thread)
    local_btn = next(b for b in at.sidebar.button if b.key == "btn_sidebar_local_wizz")
    local_btn.click().run()
    assert not at.exception

    bg_ctrl = at.session_state["bg_task_controller"]
    assert bg_ctrl.wait(timeout=10.0)
    at.run()
    assert not at.exception

    assert repo.get_stats()["snapshots"] == 1
    latest = repo.get_latest_flight_snapshots()
    assert len(latest) == 1
    assert latest[0]["wdc_price"] == 284.0
    assert latest[0]["remaining_seats"] == 3
    get_settings.cache_clear()


def test_dashboard_renders_best_round_trips_tab_with_seeded_data(
    tmp_path: Path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "ui_rt.db"
    models_dir = tmp_path / "models"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    monkeypatch.setenv("ENABLE_DIRECT_SCRAPING", "false")
    get_settings.cache_clear()

    repo = FlightRepository(db_path)
    base_dt = datetime.now(UTC) + timedelta(days=20)
    d_from = base_dt.date()
    d_to = d_from + timedelta(days=25)

    repo.add_or_update_route(
        RouteConfig(
            airline="WIZZ",
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=d_from,
            date_to=d_to,
            currency="PLN",
            target_max_price=500.0,
            trip_type=TripType.ROUND_TRIP,
            min_stay_days=7,
            max_stay_days=10,
        )
    )

    out_dep = datetime.combine(d_from + timedelta(days=2), datetime.min.time(), tzinfo=UTC) + timedelta(hours=8)
    ret_dep = datetime.combine(d_from + timedelta(days=10), datetime.min.time(), tzinfo=UTC) + timedelta(hours=16)
    repo.insert_quotes(
        [
            FlightQuote(
                airline="W6",
                flight_number="W61491",
                origin_iata="WAW",
                destination_iata="TFS",
                departure_dt=out_dep,
                arrival_dt=out_dep + timedelta(hours=5, minutes=45),
                regular_price=215.0,
                currency="PLN",
                source_provider="travelpayouts",
            ),
            FlightQuote(
                airline="W6",
                flight_number="W61492",
                origin_iata="TFS",
                destination_iata="WAW",
                departure_dt=ret_dep,
                arrival_dt=ret_dep + timedelta(hours=5, minutes=45),
                regular_price=225.0,
                currency="PLN",
                source_provider="travelpayouts",
            ),
        ]
    )

    app_file = Path(__file__).resolve().parent.parent / "src" / "flytracker" / "ui" / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=15).run()
    assert not at.exception

    # Best round trips KPI metrics rendered with combined 440 PLN price
    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values.get("Best total price") == "440 PLN"
    assert metric_values.get("Matching options") == "1"
    assert metric_values.get("Buy now options") == "1"

    # Also verify both matrix layouts build clean categorical tile heatmaps with star marker
    import pandas as pd

    from flytracker.ui.app import _build_round_trip_price_matrix_figure

    sample_mat = pd.DataFrame(
        [
            {
                "outbound_date": d_from + timedelta(days=2),
                "return_date": d_from + timedelta(days=10),
                "stay_days": 8,
                "total_price": 440.0,
                "outbound_price": 215.0,
                "return_price": 225.0,
                "outbound_flight_number": "W61491",
                "return_flight_number": "W61492",
                "currency": "PLN",
            },
            {
                "outbound_date": d_from + timedelta(days=4),
                "return_date": d_from + timedelta(days=13),
                "stay_days": 9,
                "total_price": 510.0,
                "outbound_price": 250.0,
                "return_price": 260.0,
                "outbound_flight_number": "W61493",
                "return_flight_number": "W61494",
                "currency": "PLN",
            },
        ]
    )
    for mode in ("Outbound date × Stay length", "Outbound × Return date"):
        fig = _build_round_trip_price_matrix_figure(
            sample_mat, origin="WAW", dest="TFS", currency="PLN", layout_mode=mode
        )
        assert fig.layout.xaxis.type == "category"
        assert fig.layout.yaxis.type == "category"
        trace = fig.data[0]
        assert trace.hoverongaps is False
        assert any("★ 440" in cell for row in trace.text for cell in row)
    get_settings.cache_clear()


def test_dashboard_edit_pause_delete_route_and_reset_database(
    tmp_path: Path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "ui_manage.db"
    models_dir = tmp_path / "models"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    monkeypatch.setenv("ENABLE_DIRECT_SCRAPING", "false")
    get_settings.cache_clear()

    repo = FlightRepository(db_path)
    base_dt = datetime.now(UTC) + timedelta(days=20)
    d_from = base_dt.date()
    d_to = d_from + timedelta(days=30)

    saved = repo.add_or_update_route(
        RouteConfig(
            airline="WIZZ",
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=d_from,
            date_to=d_to,
            currency="PLN",
            target_max_price=600.0,
            trip_type=TripType.ROUND_TRIP,
            min_stay_days=7,
            max_stay_days=10,
        )
    )
    assert saved.id is not None
    rid = saved.id

    repo.insert_quotes(
        [
            FlightQuote(
                airline="W6",
                flight_number="W61491",
                origin_iata="WAW",
                destination_iata="TFS",
                departure_dt=base_dt,
                arrival_dt=base_dt + timedelta(hours=5),
                regular_price=240.0,
                currency="PLN",
                source_provider="travelpayouts",
            )
        ]
    )

    app_file = Path(__file__).resolve().parent.parent / "src" / "flytracker" / "ui" / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=15).run()
    assert not at.exception

    # 1. Main list starts simple (no wizard inputs visible until Edit is clicked)
    assert not any(n.key == f"wiz_edit_{rid}_target" for n in at.number_input)
    next(b for b in at.button if b.key == f"btn_edit_route_{rid}").click().run()
    assert not at.exception

    # Wizard Step 1 -> Step 2 (edit stay days)
    next(b for b in at.button if b.key == "btn_wizard_next_1").click().run()
    assert not at.exception
    next(n for n in at.number_input if n.key == f"wiz_edit_{rid}_min_stay").set_value(5)
    next(n for n in at.number_input if n.key == f"wiz_edit_{rid}_max_stay").set_value(12)

    # Wizard Step 2 -> Step 3 (edit target price & save)
    next(b for b in at.button if b.key == "btn_wizard_next_2").click().run()
    assert not at.exception
    next(n for n in at.number_input if n.key == f"wiz_edit_{rid}_target").set_value(720.0)
    next(b for b in at.button if b.key == "btn_wizard_save").click().run()
    assert not at.exception

    # Automatically returned to clean list view after save
    assert not any(n.key == f"wiz_edit_{rid}_target" for n in at.number_input)

    routes_after_edit = repo.list_routes()
    assert len(routes_after_edit) == 1
    assert routes_after_edit[0].id == rid
    assert routes_after_edit[0].target_max_price == 720.0
    assert routes_after_edit[0].min_stay_days == 5
    assert routes_after_edit[0].max_stay_days == 12

    # 2. Pause route
    pause_btn = next(b for b in at.button if b.key == f"btn_toggle_route_{rid}")
    pause_btn.click().run()
    assert not at.exception
    assert repo.get_route(rid) is not None
    assert repo.get_route(rid).is_active is False  # type: ignore[union-attr]

    # 3. Delete route via two-step confirmation (snapshots must remain!)
    del_btn = next(b for b in at.button if b.key == f"btn_delete_route_{rid}")
    del_btn.click().run()
    assert not at.exception
    confirm_del_btn = next(b for b in at.button if b.key == f"btn_confirm_delete_route_{rid}")
    confirm_del_btn.click().run()
    assert not at.exception

    assert repo.list_routes() == []
    assert repo.get_stats()["snapshots"] == 1

    # 4. Reset database via two-step confirmation (wipes remaining snapshots)
    reset_btn = next(b for b in at.button if b.key == "btn_reset_db")
    reset_btn.click().run()
    assert not at.exception
    confirm_reset_btn = next(b for b in at.button if b.key == "btn_confirm_reset_db")
    confirm_reset_btn.click().run()
    assert not at.exception

    assert repo.get_stats()["snapshots"] == 0
    assert repo.get_stats()["flights"] == 0
    get_settings.cache_clear()


def test_dashboard_sidebar_local_fast_flights_button_saves_round_trip_quotes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "ui_ff.db"
    models_dir = tmp_path / "models"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    monkeypatch.setenv("ENABLE_DIRECT_SCRAPING", "false")
    get_settings.cache_clear()

    repo = FlightRepository(db_path)
    base_dt = datetime.now(UTC) + timedelta(days=20)
    d_from = base_dt.date()
    d_to = d_from + timedelta(days=20)
    repo.add_or_update_route(
        RouteConfig(
            airline="WIZZ",
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=d_from,
            date_to=d_to,
            currency="PLN",
            trip_type=TripType.ROUND_TRIP,
            min_stay_days=7,
            max_stay_days=10,
        )
    )

    async def _fake_ff_fetch(self, route: RouteConfig) -> list[FlightQuote]:
        dep = datetime.combine(
            route.date_from + timedelta(days=1), datetime.min.time(), tzinfo=UTC
        ) + timedelta(hours=10)
        return [
            FlightQuote(
                airline="W6",
                flight_number=f"W6{route.origin_iata}{route.destination_iata}1000",
                origin_iata=route.origin_iata,
                destination_iata=route.destination_iata,
                departure_dt=dep,
                arrival_dt=dep + timedelta(hours=5, minutes=30),
                regular_price=310.0 if route.origin_iata == "WAW" else 340.0,
                currency=route.currency,
                source_provider="fast_flights",
            )
        ]

    monkeypatch.setattr(
        "flytracker.providers.fast_flights_provider.FastFlightsProvider.fetch_quotes",
        _fake_ff_fetch,
    )

    app_file = Path(__file__).resolve().parent.parent / "src" / "flytracker" / "ui" / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=15).run()
    assert not at.exception

    # Verify Two-way sync button and Auto-push checkbox are present
    push_calls: list[bool] = []
    monkeypatch.setattr(
        "flytracker.sync.modal_sync.ModalSyncClient.push_merge_db",
        lambda self: (push_calls.append(True) or {"routes": 0, "flights": 2, "snapshots": 2}),
    )
    monkeypatch.setattr(
        "flytracker.sync.modal_sync.ModalSyncClient.two_way_sync",
        lambda self: {"pulled": {"flights": 0, "snapshots": 0}, "pushed": {"flights": 2, "snapshots": 2}},
    )

    auto_push_chk = next(c for c in at.sidebar.checkbox if c.key == "chk_ff_auto_push_modal")
    auto_push_chk.check()
    ff_btn = next(b for b in at.sidebar.button if b.key == "btn_sidebar_local_fast_flights")
    ff_btn.click().run()
    assert not at.exception

    bg_ctrl = at.session_state["bg_task_controller"]
    assert bg_ctrl.wait(timeout=10.0)
    at.run()
    assert not at.exception

    # Both outbound (WAW->TFS) and return (TFS->WAW) legs scraped, saved locally, and auto-pushed
    assert repo.get_stats()["snapshots"] == 2
    assert len(push_calls) == 1
    latest = repo.get_latest_flight_snapshots(upcoming_only=False)
    assert {(r["origin_iata"], r["destination_iata"], r["source_provider"]) for r in latest} == {
        ("WAW", "TFS", "fast_flights"),
        ("TFS", "WAW", "fast_flights"),
    }

    sync_btn = next(b for b in at.sidebar.button if b.key == "btn_two_way_sync_modal")
    sync_btn.click().run()
    assert not at.exception
    assert bg_ctrl.wait(timeout=10.0)
    at.run()
    assert not at.exception
    get_settings.cache_clear()


def test_background_task_controller_progress_and_cancel() -> None:
    import threading

    from flytracker.ui.task_runner import BackgroundTaskController, TaskContext, TaskResult

    ctrl = BackgroundTaskController()
    entered = threading.Event()
    proceed = threading.Event()

    def _worker(ctx: TaskContext) -> TaskResult:
        ctx.report_progress("Step 1 of 2", 0.5)
        ctx.append_log("started step 1")
        entered.set()
        proceed.wait(timeout=5.0)
        if ctx.is_cancelled():
            return TaskResult(message="Cancelled cleanly", level="warning")
        ctx.report_progress("Done", 1.0)
        return TaskResult(message="Completed", level="success")

    assert ctrl.start(kind="test", label="Sample task", worker_fn=_worker)
    assert entered.wait(timeout=5.0)

    snap = ctrl.get_snapshot()
    assert snap.is_active
    assert snap.phase == "Step 1 of 2"
    assert snap.progress == 0.5
    assert "started step 1" in snap.logs

    ctrl.cancel()
    assert ctrl.get_snapshot().status == "cancelling"
    proceed.set()
    assert ctrl.wait(timeout=5.0)

    done = ctrl.consume_completion()
    assert done is not None
    assert done.status == "cancelled"
    assert done.result_message == "Cancelled cleanly"
    assert not ctrl.is_active()


def test_dashboard_disables_controls_and_shows_stop_banner_while_busy(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from flytracker.ui.task_runner import BackgroundTaskController

    db_path = tmp_path / "ui_busy.db"
    models_dir = tmp_path / "models"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    monkeypatch.setenv("ENABLE_DIRECT_SCRAPING", "true")
    get_settings.cache_clear()

    repo = FlightRepository(db_path)
    base_dt = datetime.now(UTC) + timedelta(days=20)
    d_from = base_dt.date()
    d_to = d_from + timedelta(days=15)
    saved = repo.add_or_update_route(
        RouteConfig(
            airline="WIZZ",
            origin_iata="WAW",
            destination_iata="TFS",
            date_from=d_from,
            date_to=d_to,
            currency="PLN",
            trip_type=TripType.ROUND_TRIP,
            min_stay_days=5,
            max_stay_days=10,
        )
    )
    assert saved.id is not None
    rid = saved.id

    repo.insert_quotes(
        [
            FlightQuote(
                airline="W6",
                flight_number="W61491",
                origin_iata="WAW",
                destination_iata="TFS",
                departure_dt=base_dt,
                arrival_dt=base_dt + timedelta(hours=5),
                regular_price=240.0,
                currency="PLN",
                source_provider="fast_flights",
            )
        ]
    )

    ctrl = BackgroundTaskController()
    ctrl.set_state_for_testing(
        kind="fast_flights",
        label="Fetching live flights (fast_flights)",
        status="running",
        phase="Checking route 1/2: WAW -> TFS",
        progress=0.5,
        logs=["[INFO] Starting route 1"],
    )

    app_file = Path(__file__).resolve().parent.parent / "src" / "flytracker" / "ui" / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=15)
    at.session_state["bg_task_controller"] = ctrl
    at.run()
    assert not at.exception

    # Stop button MUST live at the top of the sidebar (not main) and stay enabled
    assert not any(b.key == "btn_stop_active_task" for b in at.main.button)
    stop_btn = next(b for b in at.sidebar.button if b.key == "btn_stop_active_task")
    assert stop_btn.disabled is False
    assert len(at.sidebar.progress) == 1

    # Every OTHER sidebar interactive control must be disabled
    for btn in at.sidebar.button:
        if btn.key != "btn_stop_active_task":
            assert btn.disabled is True, f"Expected sidebar button {btn.key} to be disabled"
    assert all(c.disabled for c in at.sidebar.checkbox)
    assert all(t.disabled for t in at.sidebar.toggle)

    # Read-only main-area exploration controls must stay ENABLED
    rt_sort = next(s for s in at.main.selectbox if s.key == "rt_sort_by")
    assert rt_sort.disabled is False
    charts_route = next(s for s in at.main.selectbox if s.key == "charts_route_select")
    assert charts_route.disabled is False

    # Conflicting mutating controls in Tracked routes must stay disabled
    for key in (
        "btn_open_add_route",
        f"btn_edit_route_{rid}",
        f"btn_toggle_route_{rid}",
        f"btn_delete_route_{rid}",
        "btn_reset_db",
    ):
        btn = next(b for b in at.main.button if b.key == key)
        assert btn.disabled is True, f"Expected mutating button {key} to be disabled while busy"

    # Clicking Stop in the sidebar transitions the controller to cancelling
    stop_btn.click().run()
    assert not at.exception
    assert ctrl.get_snapshot().status == "cancelling"
    get_settings.cache_clear()
