"""Direct Wizz Air Stealth Provider (Playwright browser context + JSON API interception)."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx

from flytracker.config import ProviderMode, Settings
from flytracker.models.domain import FlightQuote, RouteConfig, utc_now
from flytracker.providers.base import ProviderError

logger = logging.getLogger(__name__)

WIZZ_BUILDNUMBER_URL = "https://wizzair.com/buildnumber"
WIZZ_API_VERSION_REGEX = re.compile(r"be\.wizzair\.com/([0-9]+\.[0-9]+\.[0-9]+)/Api")
_BLOCKED_RESOURCE_TYPES = {"image", "media", "font", "stylesheet"}


def _parse_wizz_dt(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def extract_api_version(text: str, *, strict_be_url: bool = False) -> str | None:
    """Extract Wizz Air backend API version from buildnumber or HTML/network URL."""
    match = WIZZ_API_VERSION_REGEX.search(text)
    if match:
        return match.group(1)
    if strict_be_url:
        return None
    # buildnumber sometimes contains just a semver string like "29.27.0"
    semver = re.search(r"\b(\d+\.\d+\.\d+)\b", text)
    return semver.group(1) if semver else None


def parse_wizz_search_response(
    payload: dict[str, Any],
    fallback_currency: str = "PLN",
    scraped_at: datetime | None = None,
) -> list[FlightQuote]:
    """Parse Wizz Air /Api/search/search response including WDC fare & remaining seats."""
    timestamp = scraped_at or utc_now()
    quotes: list[FlightQuote] = []

    for flight in payload.get("outboundFlights") or []:
        carrier = str(flight.get("carrierCode") or "W6").upper()
        raw_num = str(flight.get("flightNumber") or "").strip().upper().replace(" ", "")
        if not raw_num:
            continue
        flight_number = raw_num if raw_num.startswith(carrier) else f"{carrier}{raw_num}"

        origin = str(flight.get("departureStation") or "").upper()
        dest = str(flight.get("arrivalStation") or "").upper()
        dep_raw = flight.get("departureDateTime")
        arr_raw = flight.get("arrivalDateTime")
        if not (origin and dest and dep_raw and arr_raw):
            continue

        fares = flight.get("fares") or []
        regular_price: float | None = None
        wdc_price: float | None = None
        currency = fallback_currency.upper()
        remaining_seats: int | None = None
        fare_class: str | None = None
        is_promo = bool(flight.get("hasPromo") or False)

        for fare in fares:
            bundle = str(fare.get("bundle") or "").upper()
            if bundle and bundle not in ("BASIC", "WDC", "REGULAR", ""):
                continue

            base_obj = fare.get("basePrice") or fare.get("fullBasePrice") or {}
            amount = base_obj.get("amount")
            if amount is None:
                continue
            amount_f = float(amount)
            fare_curr = str(base_obj.get("currencyCode") or currency).upper()
            currency = fare_curr

            is_wdc_fare = bool(fare.get("wdc")) or bundle == "WDC"
            if is_wdc_fare:
                if wdc_price is None or amount_f < wdc_price:
                    wdc_price = amount_f
            else:
                if regular_price is None or amount_f < regular_price:
                    regular_price = amount_f
                    fare_class = fare.get("fareSellKey") or fare.get("fareLock") or bundle or None
                    avail = fare.get("availableCount")
                    if avail is None:
                        avail = fare.get("remainingTicketCount")
                    if isinstance(avail, int) and avail >= 0:
                        remaining_seats = avail

            if fare.get("promotionCode") or fare.get("discountedPrice"):
                is_promo = True

        # Fallback if only WDC fare was parsed or flight has top-level remaining seats
        if regular_price is None and wdc_price is not None:
            regular_price = wdc_price
        if regular_price is None or regular_price <= 0:
            continue

        if remaining_seats is None:
            top_seats = flight.get("remainingSeats") or flight.get("availableCount")
            if isinstance(top_seats, int) and top_seats >= 0:
                remaining_seats = top_seats

        quotes.append(
            FlightQuote(
                airline=carrier,
                flight_number=flight_number,
                origin_iata=origin,
                destination_iata=dest,
                departure_dt=_parse_wizz_dt(str(dep_raw)),
                arrival_dt=_parse_wizz_dt(str(arr_raw)),
                regular_price=regular_price,
                wdc_price=wdc_price,
                currency=currency,
                remaining_seats=remaining_seats,
                fare_class=fare_class,
                is_promo_active=is_promo,
                source_provider=ProviderMode.WIZZ_DIRECT.value,
                scraped_at=timestamp,
            )
        )

    return quotes


def parse_wizz_timetable_response(
    payload: dict[str, Any],
    origin_iata: str,
    destination_iata: str,
    fallback_currency: str = "PLN",
    scraped_at: datetime | None = None,
) -> list[FlightQuote]:
    """Parse Wizz Air /Api/search/timetable 30-day calendar response."""
    timestamp = scraped_at or utc_now()
    quotes: list[FlightQuote] = []

    for entry in payload.get("outboundFlights") or []:
        dep_date_raw = entry.get("departureDate")
        price_obj = entry.get("price") or {}
        amount = price_obj.get("amount")
        if not dep_date_raw or amount is None or float(amount) <= 0:
            continue

        dep_dt = _parse_wizz_dt(str(dep_date_raw))
        arr_dt = dep_dt + timedelta(hours=2)
        currency = str(price_obj.get("currencyCode") or fallback_currency).upper()

        price_type = str(entry.get("priceType") or "").lower()
        regular_price = float(amount)
        wdc_price: float | None = None
        if price_type == "wdc":
            wdc_price = regular_price

        # Build deterministic synthetic flight number for calendar-level summary
        flight_number = f"W6CAL{dep_dt.strftime('%m%d')}"
        quotes.append(
            FlightQuote(
                airline="W6",
                flight_number=flight_number,
                origin_iata=origin_iata.upper(),
                destination_iata=destination_iata.upper(),
                departure_dt=dep_dt,
                arrival_dt=arr_dt,
                regular_price=regular_price,
                wdc_price=wdc_price,
                currency=currency,
                remaining_seats=None,
                fare_class="TIMETABLE",
                is_promo_active=False,
                source_provider=ProviderMode.WIZZ_DIRECT.value,
                scraped_at=timestamp,
            )
        )

    return quotes


class WizzAirDirectProvider:
    """Bandwidth-optimized Playwright direct scraper for Wizz Air's JSON backend.

    Features:
    - Blocks images, fonts, CSS, and media (<50 KB/scrape for proxy efficiency)
    - Discovers active Wizz Air backend API version dynamically
    - Executes `/Api/search/search` inside the warmed browser context to inherit valid TLS/cookies
    - Captures regular fare, Wizz Discount Club (WDC) fare, and remaining seat buckets
    """

    name = ProviderMode.WIZZ_DIRECT.value

    def __init__(
        self,
        settings: Settings,
        log_callback: Callable[[str], None] | None = None,
    ) -> None:
        self.settings = settings
        self._cached_api_version: str | None = settings.wizz_api_version
        self._log_callback = log_callback

    def _log(self, message: str, level: int = logging.INFO) -> None:
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        line = f"[{ts}] {message}"
        logger.log(level, "%s", message)
        if self._log_callback is not None:
            self._log_callback(line)

    async def discover_api_version(self) -> str | None:
        """Discover current Wizz Air backend API version via HTTP fast path (returns None to fallback to browser)."""
        if self._cached_api_version:
            self._log(f"Using configured/cached Wizz Air API version: {self._cached_api_version}")
            return self._cached_api_version

        proxy = self.settings.proxy_url or None
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": "text/plain,text/html,application/json;q=0.9,*/*;q=0.8",
        }
        self._log(f"Checking {WIZZ_BUILDNUMBER_URL} via HTTP (proxy={'yes' if proxy else 'no'})...")
        try:
            async with httpx.AsyncClient(
                timeout=self.settings.request_timeout_seconds,
                proxy=proxy,
                follow_redirects=True,
                headers=headers,
            ) as client:
                resp = await client.get(WIZZ_BUILDNUMBER_URL)
                snippet = resp.text[:160].replace("\n", " ").strip()
                self._log(f"HTTP /buildnumber -> status={resp.status_code}, body={snippet!r}")
                if resp.status_code == 200:
                    version = extract_api_version(resp.text)
                    if version:
                        self._cached_api_version = version
                        self._log(f"Discovered Wizz Air API version via HTTP: {version}")
                        return version
        except httpx.HTTPError as exc:
            self._log(
                f"HTTP /buildnumber request failed ({type(exc).__name__}: {exc}); will try browser discovery.",
                logging.WARNING,
            )
        return None

    async def fetch_quotes(self, route: RouteConfig) -> list[FlightQuote]:
        """Launch ephemeral stealth browser context, warm session, and query Wizz Air API."""
        self._log(
            f"Starting WizzAirDirectProvider for {route.origin_iata}->{route.destination_iata} "
            f"({route.date_from}..{route.date_to}, currency={route.currency}, "
            f"headless={self.settings.browser_headless})"
        )
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            msg = (
                "Playwright is not installed. Install browser extras with: "
                "`uv sync --extra browser && uv run playwright install chromium`"
            )
            self._log(msg, logging.ERROR)
            raise ProviderError(msg) from exc

        api_version = await self.discover_api_version()

        today = utc_now().date()
        effective_from = max(route.date_from, today)
        if effective_from > route.date_to:
            self._log(
                f"Date window {route.date_from}..{route.date_to} is in the past (today={today}); returning 0 quotes.",
                logging.WARNING,
            )
            return []

        dates: list[date] = []
        cursor = effective_from
        while cursor <= route.date_to:
            dates.append(cursor)
            cursor += timedelta(days=1)
        self._log(f"Prepared {len(dates)} date(s) to query: {dates[0]}..{dates[-1]}")

        launch_kwargs: dict[str, Any] = {
            "headless": self.settings.browser_headless,
            "args": ["--disable-blink-features=AutomationControlled"],
        }
        if self.settings.proxy_url:
            launch_kwargs["proxy"] = {"server": self.settings.proxy_url}

        quotes: list[FlightQuote] = []
        try:
            async with async_playwright() as pw:
                self._log(f"Launching Playwright Chromium (headless={self.settings.browser_headless})...")
                browser = await pw.chromium.launch(**launch_kwargs)
                self._log("Chromium launched successfully.")
                try:
                    context = await browser.new_context(
                        locale="pl-PL",
                        viewport={"width": 1366, "height": 768},
                    )
                    page = await context.new_page()

                    discovered_from_network: list[str] = []
                    seen_be_urls: list[str] = []

                    def _capture_api_version(req: Any) -> None:
                        if "be.wizzair.com" in req.url and len(seen_be_urls) < 10:
                            seen_be_urls.append(req.url)
                        v = extract_api_version(req.url, strict_be_url=True)
                        if v and not discovered_from_network:
                            discovered_from_network.append(v)

                    page.on("request", _capture_api_version)

                    async def _filter_resources(route_req: Any) -> None:
                        if route_req.request.resource_type in _BLOCKED_RESOURCE_TYPES:
                            await route_req.abort()
                        else:
                            await route_req.continue_()

                    # Block heavy assets to keep bandwidth under ~50 KB per scrape
                    await page.route("**/*", _filter_resources)

                    # Warm up session cookies & discover API version from live browser traffic/HTML
                    self._log("Navigating to https://www.wizzair.com/pl-pl ...")
                    nav_resp = await page.goto(
                        "https://www.wizzair.com/pl-pl",
                        wait_until="domcontentloaded",
                        timeout=int(self.settings.request_timeout_seconds * 1000),
                    )
                    nav_status = nav_resp.status if nav_resp else None
                    page_title = await page.title()
                    self._log(
                        f"Landing page loaded: status={nav_status}, url={page.url}, title={page_title!r}"
                    )
                    await asyncio.sleep(random.uniform(1.5, 3.0))

                    if seen_be_urls:
                        self._log(f"Observed backend URLs ({len(seen_be_urls)}): {seen_be_urls[0]}")
                    else:
                        self._log("No be.wizzair.com requests observed during initial page load.")

                    if not api_version:
                        if discovered_from_network:
                            api_version = discovered_from_network[0]
                            self._log(f"Discovered API version from network traffic: {api_version}")
                        else:
                            html = await page.content()
                            api_version = extract_api_version(html, strict_be_url=True)
                            if api_version:
                                self._log(f"Discovered API version from page HTML: {api_version}")
                            else:
                                self._log(
                                    f"Could not find be.wizzair.com/<ver>/Api in HTML (len={len(html)}).",
                                    logging.ERROR,
                                )
                        if api_version:
                            self._cached_api_version = api_version
                        else:
                            raise ProviderError(
                                "Unable to discover Wizz Air API version from browser session. "
                                "Set WIZZ_API_VERSION in .env or switch DEFAULT_PROVIDER=travelpayouts."
                            )

                    search_url = f"https://be.wizzair.com/{api_version}/Api/search/search"
                    self._log(f"Target search endpoint: {search_url}")

                    for idx, travel_date in enumerate(dates):
                        if idx > 0:
                            delay = random.uniform(2.0, 5.0)
                            self._log(f"Sleeping {delay:.1f}s before next date...")
                            await asyncio.sleep(delay)

                        body = {
                            "isFlightChange": False,
                            "flightList": [
                                {
                                    "departureStation": route.origin_iata,
                                    "arrivalStation": route.destination_iata,
                                    "departureDate": travel_date.isoformat(),
                                }
                            ],
                            "adultCount": 1,
                            "childCount": 0,
                            "infantCount": 0,
                            "wdc": True,
                        }
                        self._log(
                            f"[{idx + 1}/{len(dates)}] POST {route.origin_iata}->{route.destination_iata} "
                            f"on {travel_date}..."
                        )

                        result = await page.evaluate(
                            """async ({ url, body }) => {
                                try {
                                    const resp = await fetch(url, {
                                        method: "POST",
                                        headers: {
                                            "Content-Type": "application/json",
                                            "Accept": "application/json"
                                        },
                                        body: JSON.stringify(body),
                                        credentials: "include"
                                    });
                                    return { status: resp.status, text: await resp.text(), err: null };
                                } catch (e) {
                                    return { status: 0, text: "", err: String(e) };
                                }
                            }""",
                            {"url": search_url, "body": body},
                        )
                        if result.get("err"):
                            self._log(f"Browser fetch() threw JS error: {result['err']}", logging.ERROR)
                            raise ProviderError(f"Browser fetch error on {travel_date}: {result['err']}")

                        status = int(result["status"])
                        raw_text = str(result.get("text") or "")
                        self._log(f"Response status={status}, bytes={len(raw_text)}")

                        if status in (403, 429):
                            snippet = raw_text[:250].replace("\n", " ").strip()
                            self._log(f"Blocked response snippet: {snippet!r}", logging.ERROR)
                            raise ProviderError(
                                f"Wizz Air blocked request (HTTP {status}). "
                                "Consider configuring PROXY_URL or switching to DEFAULT_PROVIDER=travelpayouts."
                            )
                        if status != 200:
                            snippet = raw_text[:250].replace("\n", " ").strip()
                            self._log(
                                f"Non-200 HTTP {status} on {travel_date}: {snippet!r}",
                                logging.WARNING,
                            )
                            continue

                        try:
                            payload = json.loads(raw_text)
                        except json.JSONDecodeError as exc:
                            self._log(
                                f"Invalid JSON on {travel_date}: {exc}; body={raw_text[:200]!r}",
                                logging.WARNING,
                            )
                            continue

                        raw_flights = payload.get("outboundFlights") or []
                        parsed = parse_wizz_search_response(
                            payload=payload,
                            fallback_currency=route.currency,
                        )
                        self._log(
                            f"Date {travel_date}: raw outboundFlights={len(raw_flights)}, "
                            f"parsed quotes={len(parsed)}, keys={list(payload.keys())[:8]}"
                        )
                        quotes.extend(parsed)
                finally:
                    self._log("Closing Chromium browser.")
                    await browser.close()
        except ProviderError:
            raise
        except Exception as exc:
            self._log(f"Playwright runtime error ({type(exc).__name__}): {exc}", logging.ERROR)
            raise ProviderError(f"Playwright error ({type(exc).__name__}): {exc}") from exc

        self._log(f"Finished local Wizz Air scrape: total quotes collected={len(quotes)}.")
        return quotes

