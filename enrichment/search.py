"""LinkedIn discovery through Tavily or SerpAPI. A URL is accepted only with matching evidence."""
import logging
import os
import re
from typing import List, NamedTuple, Optional
from urllib.parse import urlparse

import httpx

log = logging.getLogger("lead_agent")


class Hit(NamedTuple):
    url: str
    title: str
    snippet: str


class SearchClient:
    def __init__(self, http: httpx.AsyncClient, tavily_key: str = "", serpapi_key: str = ""):
        self.http, self.tavily_key, self.serpapi_key = http, tavily_key, serpapi_key

    @classmethod
    def from_env(cls, http: httpx.AsyncClient) -> Optional["SearchClient"]:
        tavily, serp = os.getenv("TAVILY_API_KEY", ""), os.getenv("SERPAPI_API_KEY", "")
        return cls(http, tavily, serp) if tavily or serp else None

    async def search(self, query: str) -> List[Hit]:
        """Never raises; exception text is not logged because it can contain the API key."""
        try:
            if self.tavily_key:
                r = await self.http.post(
                    "https://api.tavily.com/search",
                    headers={"Authorization": f"Bearer {self.tavily_key}"},
                    json={"query": query, "max_results": 8}, timeout=20)
                r.raise_for_status()
                return [Hit(i.get("url", ""), i.get("title", ""), i.get("content", ""))
                        for i in r.json().get("results", [])]
            r = await self.http.get(
                "https://serpapi.com/search.json",
                params={"engine": "google", "q": query, "api_key": self.serpapi_key}, timeout=20)
            r.raise_for_status()
            return [Hit(i.get("link", ""), i.get("title", ""), i.get("snippet", ""))
                    for i in r.json().get("organic_results", [])]
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", "")
            log.warning("Search failed (%s %s)", type(exc).__name__, status)
            return []


def is_profile(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return (host == "linkedin.com" or host.endswith(".linkedin.com")) and parsed.path.startswith("/in/")


def has_words(text: str, phrase: str) -> bool:
    phrase = " ".join(phrase.split())
    return bool(phrase) and re.search(
        rf"(?<!\w){re.escape(phrase)}(?!\w)", " ".join(text.split()), re.I) is not None


def mentions_company(text: str, domain: str, company: str) -> bool:
    return any(has_words(text, t) for t in (domain, company, domain.split(".")[0]) if len(t) > 2)


def profile_matches(hit: Hit, person: str, domain: str, company: str) -> bool:
    """Name must be in the result title, and the company somewhere in the result."""
    return (is_profile(hit.url) and has_words(hit.title, person)
            and mentions_company(f"{hit.title} {hit.snippet}", domain, company))
