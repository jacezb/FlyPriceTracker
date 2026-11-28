"""Local-PC Semi-Automatic LLM + Playwright MCP Flight Extraction Provider.

Connects LiteLLM (defaulting to OpenAI `gpt-4o-mini`, switchable to any LiteLLM model)
to Microsoft's `@playwright/mcp` server over stdio MCP.

Design invariants:
- Local-PC only, gated behind `ENABLE_DIRECT_SCRAPING=true`.
- LLM controls its own pacing via the `wait_seconds` tool.
- Strict human-in-the-loop guardrail: if any CAPTCHA, verification prompt, Kasada (`KPSDK`)
  gate, or HTTP 429 block appears, the agent NEVER attempts to bypass or solve it.
  In visible browser mode (`headless=False`), it pauses and lets the user interact manually
  in Chromium, then resumes only after the user clicks Resume. In headless mode, it aborts
  immediately and reports the block.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import threading
import traceback
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from flytracker.config import ProviderMode, Settings
from flytracker.db.repository import FlightRepository
from flytracker.models.domain import FlightQuote, RouteConfig, utc_now
from flytracker.providers.base import ProviderError

logger = logging.getLogger(__name__)

# Denylist only non-browsing / disruptive MCP tools; expose all Playwright UI & tab tools
DISALLOWED_PLAYWRIGHT_MCP_TOOLS: frozenset[str] = frozenset(
    {
        "browser_close",
        "browser_file_upload",
        "browser_install",
    }
)

# Markers indicating a CAPTCHA / anti-bot / manual verification gate
_MANUAL_GATE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("kpsdk", "Kasada anti-bot verification gate (KPSDK)"),
    ("verify you are human", "Human verification prompt"),
    ("are you a robot", "Bot verification prompt"),
    ("g-recaptcha", "reCAPTCHA challenge"),
    ("hcaptcha", "hCaptcha challenge"),
    ("cloudflare turnstile", "Cloudflare Turnstile challenge"),
    ("cf-turnstile", "Cloudflare Turnstile challenge"),
    ("too many requests", "Rate limit / HTTP 429 block"),
    ("http 429", "HTTP 429 block"),
    ("access denied", "Access denied block"),
    ("unusual traffic", "Unusual traffic verification block"),
)

_MAX_SNAPSHOT_CHARS = 48_000
_MAX_WAIT_SECONDS = 30.0
_MIN_WAIT_SECONDS = 0.5

_SYSTEM_PROMPT = """You are a careful, patient travel-price assistant controlling a real browser via Playwright MCP tools to read publicly displayed Wizz Air flight prices, pacing your browsing calmly and naturally as a person reading the website would.

Your job:
1. **Open the Polish direct flight-selection URL immediately (do NOT open the homepage first):** Navigate directly to `https://www.wizzair.com/pl-pl/booking/select-flight/{ORIGIN}/{DEST}/{YYYY-MM-DD}/null/1/0/0/null` for the first date in the requested range.
2. Wait naturally with `wait_seconds` for the page and fares to load, take a `browser_snapshot`, and dismiss any cookie consent banner if shown (e.g., "Akceptuj wszystkie" / "Odrzuć").
3. **Inspect remaining dates calmly:** On the flight-selection page, either click the visible date-strip tabs/arrows to view other dates in the requested range OR navigate directly to the next date URL with a natural `wait_seconds` pause between requests. Always check `browser_tabs` if a new tab opens, and take a `browser_snapshot` after each transition.
4. **Strict guardrail:** NEVER attempt to bypass, click through, wait out, or solve any CAPTCHA, "verify you are human" check, Kasada gate, or access-denied page. If you see ANY verification challenge, login prompt, or blocked page, IMMEDIATELY call `request_human_action(reason=...)` so the user can handle it manually in the visible browser window.
5. Once flight search results are visible on screen, extract every matching direct flight within the requested date range (flight number if visible or `W6<ORIGIN><DEST><HHMM>`, departure/arrival ISO timestamps, regular fare, Wizz Discount Club fare if shown, remaining seats if shown like "Pozostało X miejsc w tej cenie", and currency e.g. `PLN` for `zł`) and call `submit_flight_quotes(quotes=[...])`.
6. If results clearly show no direct flights on those dates, call `report_no_flights(reason=...)`.
"""

_CUSTOM_AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "wait_seconds",
            "description": (
                "Pause execution for a chosen number of seconds (0.5 to 30.0) between browser "
                "actions or while waiting for page content to finish loading."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {
                        "type": "number",
                        "description": "Duration to wait in seconds (0.5 to 30.0).",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Brief reason for waiting.",
                    },
                },
                "required": ["seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_human_action",
            "description": (
                "Pause the agent and ask the user to click or complete a manual step in the "
                "visible browser window (e.g., CAPTCHA, human verification, cookie banner, or "
                "date picker). Execution resumes after the user clicks Resume."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Clear instruction explaining what the user should click or check in Chromium.",
                    }
                },
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_flight_quotes",
            "description": (
                "Finish the search and return all extracted direct flight quotes visible on the page."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "quotes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "airline": {"type": "string", "description": "2-letter IATA code, e.g. W6, W4, W9"},
                                "flight_number": {"type": "string", "description": "Flight number or schedule ID, e.g. W61491"},
                                "origin_iata": {"type": "string", "description": "3-letter origin IATA"},
                                "destination_iata": {"type": "string", "description": "3-letter destination IATA"},
                                "departure_dt": {"type": "string", "description": "ISO-8601 departure timestamp, e.g. 2027-01-12T07:10:00Z"},
                                "arrival_dt": {"type": "string", "description": "ISO-8601 arrival timestamp (optional if unknown)"},
                                "regular_price": {"type": "number", "description": "Standard basic fare"},
                                "wdc_price": {"type": ["number", "null"], "description": "Wizz Discount Club fare if displayed"},
                                "currency": {"type": "string", "description": "3-letter currency code, e.g. PLN, EUR"},
                                "remaining_seats": {"type": ["integer", "null"], "description": "Seats left at this price if shown"},
                                "is_promo_active": {"type": "boolean"},
                            },
                            "required": ["departure_dt", "regular_price"],
                        },
                    }
                },
                "required": ["quotes"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "report_no_flights",
            "description": "Finish cleanly when Wizz Air shows no direct flights for the requested route/dates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string"},
                },
                "required": ["reason"],
            },
        },
    },
]


def detect_manual_gate(text: str) -> str | None:
    """Detect whether page text/snapshot shows a CAPTCHA or anti-bot verification gate."""
    lowered = text.lower()
    for needle, label in _MANUAL_GATE_PATTERNS:
        if needle in lowered:
            return label
    return None


def _truncate_snapshot(text: str, max_chars: int = _MAX_SNAPSHOT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n... [snapshot truncated from {len(text)} to {max_chars} chars]"


def _prune_old_tool_messages(messages: list[dict[str, Any]], keep_recent: int = 2) -> None:
    """Replace older bulky browser snapshots in message history to keep token spend low."""
    tool_indices = [
        idx
        for idx, msg in enumerate(messages)
        if msg.get("role") == "tool" and len(str(msg.get("content") or "")) > 2000
    ]
    for idx in tool_indices[:-keep_recent]:
        messages[idx] = {
            **messages[idx],
            "content": "[previous page snapshot pruned to save context]",
        }


def _mcp_tool_to_openai_schema(tool: Any) -> dict[str, Any]:
    """Convert an MCP Tool descriptor into an OpenAI/LiteLLM function tool schema."""
    input_schema = getattr(tool, "inputSchema", None) or {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": str(tool.name),
            "description": str(getattr(tool, "description", "") or ""),
            "parameters": input_schema,
        },
    }


def _extract_mcp_result_text(result: Any) -> str:
    """Flatten MCP CallToolResult content blocks into plain text."""
    if isinstance(result, str):
        return result
    blocks = getattr(result, "content", None)
    if blocks is None:
        return str(result)
    parts: list[str] = []
    for block in blocks:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(str(text))
        else:
            parts.append(str(block))
    return "\n".join(parts)


def _parse_iso_utc(raw: str) -> datetime:
    cleaned = raw.strip()
    if len(cleaned) == 10:
        return datetime.strptime(cleaned, "%Y-%m-%d").replace(tzinfo=UTC)
    if len(cleaned) == 16 and " " in cleaned:
        return datetime.strptime(cleaned, "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def normalize_llm_submitted_quotes(
    raw_quotes: list[dict[str, Any]],
    route: RouteConfig,
    scraped_at: datetime | None = None,
) -> list[FlightQuote]:
    """Validate and normalize quotes submitted by the LLM into FlightQuote models."""
    timestamp = scraped_at or utc_now()
    quotes: list[FlightQuote] = []
    for item in raw_quotes:
        dep_raw = item.get("departure_dt")
        reg_raw = item.get("regular_price")
        if not dep_raw or reg_raw is None or float(reg_raw) <= 0:
            continue

        dep_dt = _parse_iso_utc(str(dep_raw))
        arr_raw = item.get("arrival_dt")
        arr_dt = _parse_iso_utc(str(arr_raw)) if arr_raw else dep_dt + timedelta(hours=2)
        if arr_dt <= dep_dt:
            arr_dt = dep_dt + timedelta(hours=2)

        origin = str(item.get("origin_iata") or route.origin_iata).strip().upper()
        dest = str(item.get("destination_iata") or route.destination_iata).strip().upper()
        airline = str(item.get("airline") or "W6").strip().upper()
        if airline in ("WIZZ", "WIZZAIR", "WIZZ_AIR"):
            airline = "W6"

        raw_num = str(item.get("flight_number") or "").strip().upper().replace(" ", "")
        flight_number = raw_num or f"{airline}{origin}{dest}{dep_dt.strftime('%H%M')}"

        wdc_raw = item.get("wdc_price")
        wdc_price = float(wdc_raw) if wdc_raw is not None and float(wdc_raw) > 0 else None

        seats_raw = item.get("remaining_seats")
        remaining_seats = (
            int(seats_raw) if seats_raw is not None and int(seats_raw) >= 0 else None
        )

        currency = str(item.get("currency") or route.currency).strip().upper()

        quotes.append(
            FlightQuote(
                airline=airline,
                flight_number=flight_number,
                origin_iata=origin,
                destination_iata=dest,
                departure_dt=dep_dt,
                arrival_dt=arr_dt,
                regular_price=float(reg_raw),
                wdc_price=wdc_price,
                currency=currency,
                remaining_seats=remaining_seats,
                fare_class="ECONOMY",
                is_promo_active=bool(item.get("is_promo_active", False)),
                source_provider=ProviderMode.WIZZ_LLM_MCP.value,
                scraped_at=timestamp,
            )
        )
    return quotes


async def _resolve_playwright_chromium_executable() -> str | None:
    """Return the local Playwright-managed Chromium executable path if installed."""
    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as pw:
            exe = pw.chromium.executable_path
            if exe and Path(exe).exists():
                return exe
    except Exception:  # noqa: BLE001 - optional best-effort discovery
        return None
    return None


@asynccontextmanager
async def _default_playwright_mcp_session(settings: Settings):
    """Spawn Microsoft's `@playwright/mcp` server over stdio and yield an initialized ClientSession."""
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError as exc:
        raise ProviderError(
            "MCP SDK is not installed. Run: `uv sync --extra local-ui --extra llm-mcp --extra dev`"
        ) from exc

    args = list(settings.parsed_playwright_mcp_args)
    if "--browser" not in args:
        args.extend(["--browser", "msedge"])
    if "--executable-path" not in args and "chromium" in args:
        chromium_exe = await _resolve_playwright_chromium_executable()
        if chromium_exe:
            args.extend(["--executable-path", chromium_exe])
    if settings.browser_headless and "--headless" not in args:
        args.append("--headless")

    logger.info("Launching Playwright MCP: %s %s", settings.playwright_mcp_command, " ".join(args))
    server_params = StdioServerParameters(
        command=settings.playwright_mcp_command,
        args=args,
    )
    async with (
        stdio_client(server_params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        await session.initialize()
        yield session


async def _default_litellm_caller(
    *,
    settings: Settings,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> Any:
    """Invoke LiteLLM's async completion API with the configured provider/model."""
    try:
        import litellm
    except ImportError as exc:
        raise ProviderError(
            "LiteLLM is not installed. Run: `uv sync --extra local-ui --extra llm-mcp --extra dev`"
        ) from exc

    kwargs: dict[str, Any] = {
        "model": settings.llm_model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "drop_params": True,
    }
    api_key = settings.resolved_llm_api_key
    if api_key:
        kwargs["api_key"] = api_key
    if settings.llm_base_url:
        kwargs["api_base"] = settings.llm_base_url

    return await litellm.acompletion(**kwargs)


def _format_exception_detail(exc: BaseException) -> str:
    """Unwrap anyio/Python ExceptionGroups so the real underlying error is always visible."""
    if isinstance(exc, BaseExceptionGroup):
        sub_details = [_format_exception_detail(sub) for sub in exc.exceptions]
        return "; ".join(sub_details)
    return f"{type(exc).__name__}: {exc}"


HumanPauseCallback = Callable[[str], Awaitable[bool]]


class WizzAirMcpLlmProvider:
    """Semi-automatic local-PC provider driven by LiteLLM + `@playwright/mcp`."""

    name = ProviderMode.WIZZ_LLM_MCP.value

    def __init__(
        self,
        settings: Settings,
        *,
        log_callback: Callable[[str], None] | None = None,
        human_pause_callback: HumanPauseCallback | None = None,
        mcp_session_factory: Callable[[Settings], Any] | None = None,
        llm_caller: Callable[..., Awaitable[Any]] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        abort_check: Callable[[], bool] | None = None,
    ) -> None:
        self.settings = settings
        self._log_callback = log_callback
        self._human_pause_callback = human_pause_callback
        self._mcp_session_factory = mcp_session_factory or _default_playwright_mcp_session
        self._llm_caller = llm_caller or _default_litellm_caller
        self._sleep_fn = sleep_fn or asyncio.sleep
        self._abort_check = abort_check

    def _log(self, message: str, level: int = logging.INFO) -> None:
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        line = f"[{ts}] {message}"
        logger.log(level, "%s", message)
        if self._log_callback is not None:
            self._log_callback(line)

    async def _handle_manual_pause(
        self,
        session: Any,
        reason: str,
        available_mcp_names: set[str],
    ) -> str:
        """Pause for human interaction in visible browser mode, or fail fast in headless mode."""
        if self.settings.browser_headless or self._human_pause_callback is None:
            msg = (
                f"Stopped at manual/anti-bot gate ({reason}). "
                "Re-run with visible browser enabled (headless=False) to complete this step manually, "
                "or use an official API provider like `travelpayouts`."
            )
            self._log(msg, logging.ERROR)
            raise ProviderError(msg)

        self._log(f"PAUSED FOR HUMAN ACTION: {reason}", logging.WARNING)
        should_resume = await self._human_pause_callback(reason)
        if not should_resume:
            self._log("User aborted the session during manual pause.", logging.WARNING)
            raise ProviderError(f"Aborted by user at manual pause: {reason}")

        self._log("User resumed agent. Capturing fresh browser_snapshot...")
        if "browser_snapshot" in available_mcp_names:
            snap_res = await session.call_tool("browser_snapshot", {})
            return _truncate_snapshot(_extract_mcp_result_text(snap_res))
        return "User resumed agent after manual action."

    async def fetch_quotes(self, route: RouteConfig) -> list[FlightQuote]:
        """Run an LLM-controlled Playwright MCP browser session for the given route."""
        self._log(
            f"Starting WizzAirMcpLlmProvider ({self.settings.llm_model}) for "
            f"{route.origin_iata}->{route.destination_iata} "
            f"({route.date_from}..{route.date_to}, currency={route.currency}, "
            f"headless={self.settings.browser_headless}, max_steps={self.settings.llm_mcp_max_steps})"
        )

        direct_url = (
            f"https://www.wizzair.com/pl-pl/booking/select-flight/"
            f"{route.origin_iata}/{route.destination_iata}/{route.date_from.isoformat()}/null/1/0/0/null"
        )
        user_prompt = (
            f"Find ONE-WAY direct Wizz Air flights from {route.origin_iata} to "
            f"{route.destination_iata} for dates {route.date_from.isoformat()} through "
            f"{route.date_to.isoformat()} (currency: {route.currency}). "
            f"Start directly by navigating to {direct_url} (do NOT open the homepage first). "
            "Dismiss any cookie banner if visible, pace your actions calmly between requests "
            "with `wait_seconds` as a human browsing the site would, inspect with "
            "`browser_snapshot` after each step, and check `browser_tabs` if a new tab opens. "
            "If you encounter any CAPTCHA, verification gate, or unresponsive control, call "
            "`request_human_action` immediately. "
            "When flight results appear, call `submit_flight_quotes` with every matching flight."
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        try:
            async with self._mcp_session_factory(self.settings) as session:
                tools_resp = await session.list_tools()
                raw_tools = getattr(tools_resp, "tools", tools_resp) or []
                mcp_tools = [
                    t for t in raw_tools if str(t.name) not in DISALLOWED_PLAYWRIGHT_MCP_TOOLS
                ]
                available_mcp_names = {str(t.name) for t in mcp_tools}
                self._log(
                    f"Connected to Playwright MCP. Exposed {len(mcp_tools)} browser tools: "
                    f"{sorted(available_mcp_names)}"
                )

                all_tools = [_mcp_tool_to_openai_schema(t) for t in mcp_tools] + _CUSTOM_AGENT_TOOLS

                for step in range(1, self.settings.llm_mcp_max_steps + 1):
                    if self._abort_check and self._abort_check():
                        raise ProviderError("Aborted by user.")

                    _prune_old_tool_messages(messages, keep_recent=2)
                    self._log(f"[Step {step}/{self.settings.llm_mcp_max_steps}] Asking {self.settings.llm_model}...")
                    try:
                        response = await self._llm_caller(
                            settings=self.settings,
                            messages=messages,
                            tools=all_tools,
                        )
                    except Exception as llm_exc:
                        detail = _format_exception_detail(llm_exc)
                        self._log(f"LLM completion failed: {detail}", logging.ERROR)
                        raise ProviderError(f"LLM completion failed: {detail}") from llm_exc
                    choice = response.choices[0]
                    assistant_msg = choice.message
                    tool_calls = getattr(assistant_msg, "tool_calls", None) or []

                    # Record assistant turn cleanly for LiteLLM conversation continuity
                    assistant_entry: dict[str, Any] = {
                        "role": "assistant",
                        "content": getattr(assistant_msg, "content", None) or "",
                    }
                    if tool_calls:
                        assistant_entry["tool_calls"] = [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in tool_calls
                        ]
                    messages.append(assistant_entry)

                    if not tool_calls:
                        text = str(getattr(assistant_msg, "content", "") or "").strip()
                        self._log(f"LLM responded without tool calls: {text[:200]!r}")
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Please continue using the available tools, or call "
                                    "`submit_flight_quotes`, `report_no_flights`, or "
                                    "`request_human_action`."
                                ),
                            }
                        )
                        continue

                    for tc in tool_calls:
                        if self._abort_check and self._abort_check():
                            raise ProviderError("Aborted by user.")

                        fn_name = str(tc.function.name)
                        try:
                            fn_args = json.loads(tc.function.arguments or "{}")
                        except json.JSONDecodeError:
                            fn_args = {}

                        if fn_name == "submit_flight_quotes":
                            raw_quotes = fn_args.get("quotes") or []
                            quotes = normalize_llm_submitted_quotes(raw_quotes, route)
                            self._log(
                                f"LLM submitted {len(raw_quotes)} raw quote(s) -> "
                                f"validated {len(quotes)} FlightQuote(s)."
                            )
                            return quotes

                        if fn_name == "report_no_flights":
                            reason = str(fn_args.get("reason") or "No flights found")
                            self._log(f"LLM reported no flights: {reason}")
                            return []

                        if fn_name == "wait_seconds":
                            raw_sec = float(fn_args.get("seconds", 2.0))
                            clamped = max(_MIN_WAIT_SECONDS, min(_MAX_WAIT_SECONDS, raw_sec))
                            wait_reason = str(fn_args.get("reason") or "LLM pacing")
                            self._log(f"LLM chose to wait {clamped:.1f}s ({wait_reason}).")
                            await self._sleep_fn(clamped)
                            tool_output = f"Waited {clamped:.1f} seconds."

                        elif fn_name == "request_human_action":
                            reason = str(fn_args.get("reason") or "Manual interaction requested")
                            tool_output = await self._handle_manual_pause(
                                session=session,
                                reason=reason,
                                available_mcp_names=available_mcp_names,
                            )

                        elif fn_name in available_mcp_names:
                            self._log(f"Calling Playwright MCP `{fn_name}` args={fn_args}")
                            mcp_result = await session.call_tool(fn_name, fn_args)
                            raw_text = _extract_mcp_result_text(mcp_result)
                            tool_output = _truncate_snapshot(raw_text)

                            gate = detect_manual_gate(raw_text)
                            if gate is not None:
                                self._log(f"Detected gate in Playwright output: {gate}", logging.WARNING)
                                tool_output = await self._handle_manual_pause(
                                    session=session,
                                    reason=f"Detected {gate}. Please inspect/click in Chromium if appropriate, then click Resume.",
                                    available_mcp_names=available_mcp_names,
                                )
                        else:
                            tool_output = f"Tool `{fn_name}` is not allowed."
                            self._log(tool_output, logging.WARNING)

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": fn_name,
                                "content": tool_output,
                            }
                        )

                raise ProviderError(
                    f"LLM reached max step limit ({self.settings.llm_mcp_max_steps}) without "
                    "submitting flight quotes."
                )
        except ProviderError:
            raise
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            detail = _format_exception_detail(exc)
            self._log(f"LLM/MCP runtime error: {detail}", logging.ERROR)
            raise ProviderError(f"LLM/MCP error: {detail}") from exc


class McpRunController:
    """Thread-safe controller for running `WizzAirMcpLlmProvider` with live UI Pause/Resume."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._resume_event = threading.Event()
        self._aborted = False
        self._thread: threading.Thread | None = None

        self.status: str = "idle"
        self.pause_reason: str | None = None
        self.logs: list[str] = []
        self.quotes: list[FlightQuote] = []
        self.inserted_count: int = 0
        self.error_message: str | None = None

    def _append_log(self, line: str) -> None:
        with self._lock:
            self.logs.append(line)

    def get_snapshot(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of controller state for Streamlit fragments."""
        with self._lock:
            return {
                "status": self.status,
                "pause_reason": self.pause_reason,
                "logs": list(self.logs),
                "quotes": list(self.quotes),
                "inserted_count": self.inserted_count,
                "error_message": self.error_message,
            }

    def resume(self) -> None:
        """Signal the paused background worker to resume after manual user action."""
        with self._lock:
            self._aborted = False
            if self.status == "paused_for_human":
                self.status = "running"
                self.pause_reason = None
        self._resume_event.set()

    def abort(self) -> None:
        """Request immediate shutdown of the background MCP browser session."""
        with self._lock:
            self._aborted = True
            self.status = "aborted"
            self.pause_reason = None
        self._resume_event.set()

    def start(
        self,
        *,
        settings: Settings,
        db_path: Path,
        route: RouteConfig,
    ) -> None:
        """Start the semi-automatic LLM + Playwright MCP session in a background thread."""
        with self._lock:
            self._aborted = False
            self._resume_event.clear()
            self.status = "running"
            self.pause_reason = None
            self.logs = []
            self.quotes = []
            self.inserted_count = 0
            self.error_message = None

        async def _pause_for_human(reason: str) -> bool:
            with self._lock:
                self.status = "paused_for_human"
                self.pause_reason = reason
                self._resume_event.clear()
            # Wait asynchronously so the event loop stays responsive
            await asyncio.to_thread(self._resume_event.wait)
            with self._lock:
                return not self._aborted

        def _is_aborted() -> bool:
            with self._lock:
                return self._aborted

        def _worker() -> None:
            loop = asyncio.ProactorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                provider = WizzAirMcpLlmProvider(
                    settings=settings,
                    log_callback=self._append_log,
                    human_pause_callback=_pause_for_human,
                    abort_check=_is_aborted,
                )
                quotes = loop.run_until_complete(provider.fetch_quotes(route))
                repo = FlightRepository(db_path)
                inserted, _ = repo.insert_quotes(quotes)
                self._append_log(f"[DB] Inserted {inserted} snapshot(s) into {db_path}")
                with self._lock:
                    self.quotes = quotes
                    self.inserted_count = inserted
                    self.status = "completed"
            except ProviderError as exc:
                self._append_log(f"[ERROR] {exc}")
                with self._lock:
                    self.error_message = str(exc)
                    self.status = "aborted" if self._aborted else "error"
            except Exception as exc:  # noqa: BLE001 - capture full traceback for diagnostics
                tb = traceback.format_exc()
                self._append_log(f"[ERROR] {type(exc).__name__}: {exc}\n{tb}")
                with self._lock:
                    self.error_message = f"{type(exc).__name__}: {exc}"
                    self.status = "error"
            finally:
                loop.close()

        self._thread = threading.Thread(target=_worker, name="flytracker-mcp-llm", daemon=True)
        self._thread.start()
