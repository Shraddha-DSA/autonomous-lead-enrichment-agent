"""Headless browsing with retries, bot-wall / soft-404 detection, robots.txt and SSRF guard."""
import asyncio
import ipaddress
import logging
import socket
from typing import List, Optional, Tuple
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

from playwright.async_api import Browser, async_playwright

from .config import Settings

log = logging.getLogger("lead_agent")
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/140.0 Safari/537.36")
BLOCK_MARKERS = ("just a moment", "verify you are human", "access denied",
                 "enable javascript and cookies", "checking your browser")
SOFT_404 = ("404", "page not found", "page can't be found", "page can’t be found")
COMMON_PATHS = ["/about", "/company", "/team", "/contact", "/pricing"]
PRIORITY = ["about", "team", "leadership", "company", "who-we-are", "founders", "contact",
            "pricing", "careers", "press", "legal", "privacy"]
SKIP_SEGMENTS = {"blog", "docs", "login", "signin", "signup", "changelog", "api"}
SKIP_SUFFIXES = (".pdf", ".zip", ".png", ".jpg", ".svg", ".xml", ".json", ".mp4")


def bare_host(url: str) -> str:
    return (urlparse(url).hostname or "").lower().removeprefix("www.")


def same_site(url: str, site: str) -> bool:
    host = bare_host(url)
    return host == site or host.endswith("." + site)


async def is_public_host(url: str) -> bool:
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(
            urlparse(url).hostname, None, type=socket.SOCK_STREAM)
        return all(ipaddress.ip_address(i[4][0].split("%")[0]).is_global for i in infos)
    except (OSError, ValueError, TypeError):
        return False


class BrowserManager:
    """One shared Chromium, relaunched if it crashes."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self._pw = self._browser = None

    async def get(self) -> Browser:
        async with self._lock:
            if self._pw is None:
                self._pw = await async_playwright().start()
            if self._browser is None or not self._browser.is_connected():
                self._browser = await self._pw.chromium.launch(headless=True)
            return self._browser

    async def close(self):
        if self._browser:
            await self._browser.close()
        if self._pw:
            await self._pw.stop()


class SiteSession:
    """An isolated browser context for one domain."""

    def __init__(self, manager: BrowserManager, settings: Settings):
        self.manager, self.settings = manager, settings
        self.context = None
        self.robots: Optional[RobotFileParser] = None

    async def __aenter__(self):
        browser = await self.manager.get()
        self.context = await browser.new_context(user_agent=USER_AGENT,
                                                 viewport={"width": 1366, "height": 900})
        await self.context.route("**/*", self._filter)
        return self

    async def __aexit__(self, *exc):
        try:
            await self.context.close()
        except Exception:
            pass

    @staticmethod
    async def _filter(route):
        if route.request.resource_type in ("image", "media", "font"):
            await route.abort()
        else:
            await route.continue_()

    async def load_robots(self, start_url: str):
        if not self.settings.respect_robots:
            return
        if not self.settings.allow_private_hosts and not await is_public_host(start_url):
            return
        try:
            response = await self.context.request.get(urljoin(start_url, "/robots.txt"), timeout=8000)
            if response.ok:
                self.robots = RobotFileParser()
                self.robots.parse((await response.text()).splitlines())
        except Exception:
            log.debug("No robots.txt for %s", start_url)

    async def fetch(self, url: str) -> Tuple[Optional[Tuple[str, str]], str]:
        """Return ((html, final_url), "") or (None, reason). Never raises."""
        if not self.settings.allow_private_hosts and not await is_public_host(url):
            return None, "host is private or does not resolve"
        if self.robots and not self.robots.can_fetch(USER_AGENT, url):
            return None, "disallowed by robots.txt"
        reason = "unknown error"
        for attempt in range(2):
            page = None
            try:
                page = await self.context.new_page()
                response = await page.goto(url, wait_until="domcontentloaded",
                                           timeout=self.settings.page_timeout_ms)
                status = response.status if response else 0
                if status == 429 or status >= 500:
                    reason = f"HTTP {status}"
                    await asyncio.sleep(2 * (attempt + 1))
                    continue
                if status >= 400 or status == 0:
                    return None, f"HTTP {status}"
                try:  # let client-side rendering settle; chatty sites never go idle
                    await page.wait_for_load_state("networkidle", timeout=5000)
                except Exception:
                    pass
                body = (await page.inner_text("body", timeout=5000)).strip()
                if len(body) < 200:
                    await page.wait_for_timeout(2500)
                    body = (await page.inner_text("body", timeout=5000)).strip()
                lowered, title = body.lower(), (await page.title()).lower()
                if len(body) < 3000 and any(m in lowered or m in title for m in BLOCK_MARKERS):
                    return None, "bot wall"
                if len(body) < 1500 and any(m in title or m in lowered[:200] for m in SOFT_404):
                    return None, "soft 404"
                if len(body) < 100:
                    return None, "empty page"
                if not self.settings.allow_private_hosts and not await is_public_host(page.url):
                    return None, "redirected to a private host"
                return (await page.content(), page.url), ""
            except Exception as exc:
                reason = (str(exc).splitlines() or [type(exc).__name__])[0][:150]
                if "ERR_NAME_NOT_RESOLVED" in reason or "ERR_CERT" in reason:
                    break
            finally:
                if page:
                    try:
                        await page.close()
                    except Exception:
                        pass
        return None, reason


def rank_candidates(links: dict, base_url: str, site: str, visited: set) -> List[Tuple[str, str]]:
    """Filter internal links and order them by likely usefulness (also the non-LLM fallback)."""
    scored = {}
    guesses = {urljoin(base_url, p): "(guessed path)" for p in COMMON_PATHS}
    for url, label in list(links.items()) + list(guesses.items()):
        parsed = urlparse(url)
        parts = [p for p in parsed.path.lower().split("/") if p]
        clean = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")
        if (not same_site(url, site) or not parts or len(parts) > 3 or clean in visited
                or clean in scored or SKIP_SEGMENTS & set(parts) or parsed.path.endswith(SKIP_SUFFIXES)):
            continue
        words = set(parts[-1].split("-")) | {parts[-1]} | set(label.lower().split())
        rank = next((i for i, k in enumerate(PRIORITY) if k in words), len(PRIORITY))
        if label == "(guessed path)":
            rank += 0.5
        scored[clean] = (rank, len(clean), label)
    return [(u, v[2]) for u, v in sorted(scored.items(), key=lambda kv: kv[1][:2])][:40]
