"""All tunables. Every value can be overridden with an environment variable."""
import os
from dataclasses import dataclass, field
from datetime import date

from dotenv import load_dotenv

load_dotenv()

DEFAULT_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]


def _int(name: str, default: int) -> int:
    return int(os.getenv(name) or default)


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if not value else value.strip().lower() in ("1", "true", "yes")


@dataclass
class Settings:
    model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite")
    thinking_level: str = field(default_factory=lambda: os.getenv("GEMINI_THINKING_LEVEL", ""))
    concurrency: int = field(default_factory=lambda: _int("CONCURRENCY", 3))
    llm_concurrency: int = field(default_factory=lambda: _int("LLM_CONCURRENCY", 2))
    llm_attempts: int = field(default_factory=lambda: _int("LLM_ATTEMPTS", 5))
    max_pages: int = field(default_factory=lambda: _int("MAX_PAGES", 7))
    agent_rounds: int = field(default_factory=lambda: _int("AGENT_ROUNDS", 2))
    page_timeout_ms: int = field(default_factory=lambda: _int("PAGE_TIMEOUT_MS", 20_000))
    domain_timeout_s: int = field(default_factory=lambda: _int("DOMAIN_TIMEOUT_S", 240))
    max_chars_per_page: int = field(default_factory=lambda: _int("MAX_CHARS_PER_PAGE", 6_000))
    max_chars_total: int = field(default_factory=lambda: _int("MAX_CHARS_TOTAL", 28_000))
    max_search_queries: int = field(default_factory=lambda: _int("MAX_SEARCH_QUERIES", 6))
    search_cost_per_query: float = field(
        default_factory=lambda: float(os.getenv("SEARCH_COST_PER_QUERY") or 0))
    respect_robots: bool = field(default_factory=lambda: _bool("RESPECT_ROBOTS", True))
    allow_private_hosts: bool = field(default_factory=lambda: _bool("ALLOW_PRIVATE_HOSTS", False))


def prices(model: str, today: date = None):
    """USD per 1M tokens as (input, cached input, output), or None if unknown.

    Paid standard tier, collected from third-party price trackers in Dec 2026.
    Verify on https://ai.google.dev/gemini-api/docs/pricing before relying on them.
    """
    flash = (0.75, 0.075, 3.75) if (today or date.today()) < date(2027, 1, 1) else (1.50, 0.15, 7.50)
    return {
        "gemini-3.5-flash-lite": (0.30, 0.03, 2.50),
        "gemini-3.1-flash-lite": (0.25, 0.025, 1.50),
        "gemini-3.8-flash": flash,
        "gemini-3.6-flash": flash,
    }.get(model)
