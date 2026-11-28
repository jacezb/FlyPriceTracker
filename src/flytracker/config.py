"""Application settings and provider configuration."""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderMode(str, Enum):
    """Supported flight price acquisition modes."""

    TRAVELPAYOUTS = "travelpayouts"
    FAST_FLIGHTS = "fast_flights"
    SERPAPI = "serpapi"
    KIWI = "kiwi"
    WIZZ_DIRECT = "wizz_direct"
    WIZZ_LLM_MCP = "wizz_llm_mcp"
    HYBRID = "hybrid"


class Settings(BaseSettings):
    """Environment-backed runtime configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    default_provider: ProviderMode = Field(default=ProviderMode.TRAVELPAYOUTS)
    enable_direct_scraping: bool = Field(
        default=False,
        description="Enable direct airline browser scraping providers and UI controls",
    )
    default_currency: str = Field(default="PLN")
    default_airlines: str = Field(default="W6,W4,W9")

    db_path: Path = Field(default=Path("data/flytracker.db"))
    models_dir: Path = Field(default=Path("data/models"))

    # Official flight API credentials
    travelpayouts_api_token: str | None = Field(default=None)
    travelpayouts_market: str = Field(default="pl")
    serpapi_api_key: str | None = Field(default=None)
    kiwi_api_key: str | None = Field(default=None)

    # Direct Wizz Air scraping settings
    proxy_url: str | None = Field(default=None)
    browser_headless: bool = Field(default=True)
    wizz_api_version: str | None = Field(default=None)
    request_timeout_seconds: float = Field(default=30.0)

    # Local-PC LLM + Playwright MCP settings (LiteLLM, OpenAI default)
    llm_model: str = Field(default="gpt-4o-mini")
    llm_api_key: str | None = Field(default=None)
    openai_api_key: str | None = Field(default=None)
    llm_base_url: str | None = Field(default=None)
    llm_mcp_max_steps: int = Field(default=40, ge=5, le=100)
    playwright_mcp_command: str = Field(default="npx")
    playwright_mcp_args: str = Field(default="-y,@playwright/mcp@latest,--browser,msedge")

    # Hybrid orchestration settings
    hybrid_deep_check_threshold_ratio: float = Field(default=1.05)

    # Notifications (Apprise URLs, comma-separated)
    alert_urls: str = Field(default="")
    alert_cooldown_hours: int = Field(default=12)

    # Modal.com deployment settings
    modal_app_name: str = Field(default="flypricetracker")
    modal_volume_name: str = Field(default="flytracker-data")
    modal_secret_name: str = Field(default="flytracker-secrets")

    @field_validator(
        "travelpayouts_api_token",
        "serpapi_api_key",
        "kiwi_api_key",
        "proxy_url",
        "wizz_api_version",
        "llm_api_key",
        "openai_api_key",
        "llm_base_url",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        """Normalize blank .env / Modal Secret values like `PROXY_URL=` to None."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def resolved_llm_api_key(self) -> str | None:
        """Return explicit LLM_API_KEY or fallback OPENAI_API_KEY for OpenAI models."""
        if self.llm_api_key:
            return self.llm_api_key
        if "/" not in self.llm_model or self.llm_model.lower().startswith("openai/"):
            return self.openai_api_key
        return None

    @property
    def parsed_playwright_mcp_args(self) -> list[str]:
        """Parsed argument list for launching @playwright/mcp."""
        return [arg.strip() for arg in self.playwright_mcp_args.split(",") if arg.strip()]

    @property
    def airline_codes(self) -> list[str]:
        """Parsed list of IATA airline codes."""
        return [code.strip().upper() for code in self.default_airlines.split(",") if code.strip()]

    @property
    def parsed_alert_urls(self) -> list[str]:
        """Parsed list of Apprise notification URLs."""
        return [u.strip() for u in self.alert_urls.split(",") if u.strip()]

    @property
    def available_providers(self) -> list[ProviderMode]:
        """Return provider modes enabled under the current configuration."""
        direct_modes = {
            ProviderMode.WIZZ_DIRECT,
            ProviderMode.WIZZ_LLM_MCP,
            ProviderMode.HYBRID,
        }
        if self.enable_direct_scraping:
            return list(ProviderMode)
        return [mode for mode in ProviderMode if mode not in direct_modes]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()

