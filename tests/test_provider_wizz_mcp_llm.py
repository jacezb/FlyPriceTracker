"""Unit tests for semi-automatic LLM + Playwright MCP provider (`wizz_llm_mcp`)."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest

from flytracker.config import ProviderMode, Settings
from flytracker.models.domain import RouteConfig
from flytracker.providers.base import ProviderError, create_provider
from flytracker.providers.wizzair_mcp_llm import (
    WizzAirMcpLlmProvider,
    _format_exception_detail,
    detect_manual_gate,
    normalize_llm_submitted_quotes,
)


class _FakeMcpSession:
    """In-memory stub of mcp.ClientSession for deterministic unit testing."""

    def __init__(self, responses: dict[str, list[str]]) -> None:
        self._responses = {k: list(v) for k, v in responses.items()}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> Any:
        tools = [
            SimpleNamespace(name="browser_navigate", description="Navigate", inputSchema={"type": "object", "properties": {"url": {"type": "string"}}}),
            SimpleNamespace(name="browser_snapshot", description="Snapshot", inputSchema={"type": "object", "properties": {}}),
            SimpleNamespace(name="browser_click", description="Click", inputSchema={"type": "object", "properties": {"ref": {"type": "string"}}}),
            SimpleNamespace(name="browser_tabs", description="Manage tabs", inputSchema={"type": "object", "properties": {}}),
            SimpleNamespace(name="browser_fill_form", description="Fill form", inputSchema={"type": "object", "properties": {}}),
            SimpleNamespace(name="browser_file_upload", description="Disallowed upload", inputSchema={"type": "object", "properties": {}}),
        ]
        return SimpleNamespace(tools=tools)

    async def call_tool(self, name: str, args: dict[str, Any]) -> Any:
        self.calls.append((name, args))
        queue = self._responses.get(name, [])
        text = queue.pop(0) if queue else "ok"
        return SimpleNamespace(content=[SimpleNamespace(text=text)])


def _llm_tool_response(calls: list[tuple[str, dict[str, Any]]]) -> Any:
    tool_calls = [
        SimpleNamespace(
            id=f"call_{idx}",
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        for idx, (name, args) in enumerate(calls)
    ]
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=tool_calls))]
    )


def test_detect_manual_gate_patterns() -> None:
    assert detect_manual_gate("window.KPSDK = {};") is not None
    assert detect_manual_gate("Please verify you are human to continue") is not None
    assert detect_manual_gate("HTTP 429 Too Many Requests") is not None
    assert detect_manual_gate("WAW to TFS - PLN 349 - 2 seats left") is None


def test_normalize_llm_submitted_quotes() -> None:
    route = RouteConfig(
        origin_iata="WAW",
        destination_iata="TFS",
        date_from=date(2027, 1, 10),
        date_to=date(2027, 1, 14),
        currency="PLN",
    )
    quotes = normalize_llm_submitted_quotes(
        [
            {
                "flight_number": "W6 1491",
                "departure_dt": "2027-01-12T07:10:00Z",
                "arrival_dt": "2027-01-12T13:05:00Z",
                "regular_price": 349.0,
                "wdc_price": 304.0,
                "remaining_seats": 2,
                "currency": "PLN",
            }
        ],
        route,
    )
    assert len(quotes) == 1
    q = quotes[0]
    assert q.flight_number == "W61491"
    assert q.regular_price == 349.0
    assert q.wdc_price == 304.0
    assert q.remaining_seats == 2
    assert q.source_provider == ProviderMode.WIZZ_LLM_MCP.value


async def test_mcp_llm_loop_with_llm_chosen_wait_and_submit() -> None:
    session = _FakeMcpSession(
        {
            "browser_navigate": ["Loaded wizzair.com"],
            "browser_snapshot": ["Flight W61491 2027-01-12 07:10 Regular 349 PLN WDC 304 PLN 2 seats left"],
        }
    )

    @asynccontextmanager
    async def _factory(_settings):
        yield session

    turns = [
        _llm_tool_response([("browser_navigate", {"url": "https://www.wizzair.com/en-gb"})]),
        _llm_tool_response([("wait_seconds", {"seconds": 3.5, "reason": "Let page settle"})]),
        _llm_tool_response([("browser_snapshot", {})]),
        _llm_tool_response(
            [
                (
                    "submit_flight_quotes",
                    {
                        "quotes": [
                            {
                                "flight_number": "W61491",
                                "departure_dt": "2027-01-12T07:10:00Z",
                                "regular_price": 349.0,
                                "wdc_price": 304.0,
                                "remaining_seats": 2,
                            }
                        ]
                    },
                )
            ]
        ),
    ]

    exposed_tool_names: list[str] = []

    async def _fake_llm(*, settings, messages, tools):
        if not exposed_tool_names:
            exposed_tool_names.extend(t["function"]["name"] for t in tools)
        return turns.pop(0)

    slept: list[float] = []

    async def _fake_sleep(sec: float) -> None:
        slept.append(sec)

    settings = Settings(enable_direct_scraping=True, browser_headless=False)
    route = RouteConfig(
        origin_iata="WAW",
        destination_iata="TFS",
        date_from=date(2027, 1, 10),
        date_to=date(2027, 1, 14),
        currency="PLN",
    )
    provider = WizzAirMcpLlmProvider(
        settings=settings,
        mcp_session_factory=_factory,
        llm_caller=_fake_llm,
        sleep_fn=_fake_sleep,
    )
    quotes = await provider.fetch_quotes(route)

    # Disallowed MCP tools (like browser_file_upload) must NOT be exposed; tab/form tools ARE exposed
    assert "browser_file_upload" not in exposed_tool_names
    assert "browser_tabs" in exposed_tool_names
    assert "browser_fill_form" in exposed_tool_names
    assert "wait_seconds" in exposed_tool_names
    assert "request_human_action" in exposed_tool_names
    assert slept == [3.5]
    assert len(quotes) == 1
    assert quotes[0].wdc_price == 304.0
    assert quotes[0].remaining_seats == 2


async def test_mcp_llm_pauses_for_human_on_gate_and_resumes_in_visible_mode() -> None:
    session = _FakeMcpSession(
        {
            "browser_navigate": ["Please verify you are human (KPSDK challenge)"],
            "browser_snapshot": ["Flights loaded: W61491 2027-01-12 07:10 319 PLN"],
        }
    )

    @asynccontextmanager
    async def _factory(_settings):
        yield session

    turns = [
        _llm_tool_response([("browser_navigate", {"url": "https://www.wizzair.com/en-gb"})]),
        _llm_tool_response(
            [
                (
                    "submit_flight_quotes",
                    {
                        "quotes": [
                            {
                                "flight_number": "W61491",
                                "departure_dt": "2027-01-12T07:10:00Z",
                                "regular_price": 319.0,
                            }
                        ]
                    },
                )
            ]
        ),
    ]

    async def _fake_llm(*, settings, messages, tools):
        return turns.pop(0)

    pause_reasons: list[str] = []

    async def _human_resume(reason: str) -> bool:
        pause_reasons.append(reason)
        return True

    settings = Settings(enable_direct_scraping=True, browser_headless=False)
    route = RouteConfig(
        origin_iata="WAW",
        destination_iata="TFS",
        date_from=date(2027, 1, 10),
        date_to=date(2027, 1, 14),
    )
    provider = WizzAirMcpLlmProvider(
        settings=settings,
        human_pause_callback=_human_resume,
        mcp_session_factory=_factory,
        llm_caller=_fake_llm,
    )
    quotes = await provider.fetch_quotes(route)

    assert len(pause_reasons) == 1
    assert "KPSDK" in pause_reasons[0] or "verification" in pause_reasons[0].lower()
    # After resume, provider automatically captured a fresh browser_snapshot
    assert any(name == "browser_snapshot" for name, _ in session.calls)
    assert len(quotes) == 1
    assert quotes[0].regular_price == 319.0


async def test_mcp_llm_aborts_immediately_in_headless_mode_on_gate() -> None:
    session = _FakeMcpSession(
        {"browser_navigate": ["Access denied - HTTP 429 Too Many Requests"]}
    )

    @asynccontextmanager
    async def _factory(_settings):
        yield session

    turns = [_llm_tool_response([("browser_navigate", {"url": "https://www.wizzair.com/en-gb"})])]

    async def _fake_llm(*, settings, messages, tools):
        return turns.pop(0)

    settings = Settings(enable_direct_scraping=True, browser_headless=True)
    route = RouteConfig(
        origin_iata="WAW",
        destination_iata="TFS",
        date_from=date(2027, 1, 10),
        date_to=date(2027, 1, 14),
    )
    provider = WizzAirMcpLlmProvider(
        settings=settings,
        mcp_session_factory=_factory,
        llm_caller=_fake_llm,
    )
    with pytest.raises(ProviderError, match="Stopped at manual/anti-bot gate"):
        await provider.fetch_quotes(route)


def test_mcp_llm_factory_respects_enable_direct_scraping_and_defaults() -> None:
    disabled = Settings(enable_direct_scraping=False)
    assert ProviderMode.WIZZ_LLM_MCP not in disabled.available_providers
    with pytest.raises(ProviderError, match="ENABLE_DIRECT_SCRAPING=false"):
        create_provider(ProviderMode.WIZZ_LLM_MCP, disabled)

    enabled = Settings(enable_direct_scraping=True, llm_model="gpt-4o-mini")
    assert ProviderMode.WIZZ_LLM_MCP in enabled.available_providers
    p = create_provider(ProviderMode.WIZZ_LLM_MCP, enabled)
    assert p.name == "wizz_llm_mcp"
    assert enabled.llm_model == "gpt-4o-mini"

    eg = ExceptionGroup("TaskGroup", [ValueError("Invalid model parameter")])
    assert "ValueError: Invalid model parameter" in _format_exception_detail(eg)
