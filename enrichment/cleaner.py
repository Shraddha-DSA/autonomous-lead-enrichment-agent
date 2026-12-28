"""Rendered HTML -> compact text, plus emails and links taken directly from the DOM."""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Set
from urllib.parse import unquote, urldefrag, urljoin

from bs4 import BeautifulSoup

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
OBFUSCATED_RE = re.compile(
    r"([\w.+-]+)\s*[\[\(]\s*at\s*[\]\)]\s*([\w-]+(?:\s*[\[\(]\s*dot\s*[\]\)]\s*[\w-]+)+)", re.I)
ASSET_SUFFIXES = (".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif", ".js", ".css")
PLACEHOLDER_DOMAINS = {"example.com", "example.org", "yourdomain.com", "domain.com", "email.com",
                       "company.com", "acme.com", "sentry.io", "wixpress.com"}
PLACEHOLDER_LOCALS = {"you", "your", "name", "user", "username", "john.doe", "jane.doe"}
NOISE_RE = re.compile(r"cookie|consent|gdpr|newsletter-popup", re.I)
KEY_LINE_RE = re.compile(
    r"founder|\bceo\b|\bcto\b|\bcoo\b|\bchief\b|president|head of|\bvp\b|leadership|@|linkedin", re.I)


@dataclass
class PageData:
    url: str
    text: str
    emails: Set[str]
    linkedin: List[str]
    links: Dict[str, str] = field(default_factory=dict)  # url -> anchor text


def normalize_linkedin(url: str) -> str:
    url = url.split("?")[0].split("#")[0].rstrip("/").lower()
    return re.sub(r"^https?://([a-z]{2,3}\.)?", "", url)


def _decode_cfemail(encoded: str) -> str:
    """Decode Cloudflare's email obfuscation."""
    try:
        key = int(encoded[:2], 16)
        return "".join(chr(int(encoded[i:i + 2], 16) ^ key) for i in range(2, len(encoded), 2))
    except ValueError:
        return ""


def _valid_email(email: str, site_domain: str, from_mailto: bool) -> bool:
    local, _, host = email.partition("@")
    if email.endswith(ASSET_SUFFIXES) or host in PLACEHOLDER_DOMAINS or local in PLACEHOLDER_LOCALS:
        return host == site_domain and local not in PLACEHOLDER_LOCALS
    # Off-domain addresses in body text are usually demo data; keep them only if clickable.
    return from_mailto or host == site_domain or host.endswith("." + site_domain)


def _trim(lines: List[str], limit: int) -> str:
    """Fit the budget while keeping leadership and contact lines from anywhere on the page."""
    text = "\n".join(lines)
    if len(text) <= limit:
        return text
    keep, used = set(), 0
    hits = [j for i, line in enumerate(lines) if KEY_LINE_RE.search(line)
            for j in (i, i - 1, i + 1, i - 2) if 0 <= j < len(lines)]
    for i in hits:  # up to 40% of the budget for keyword context
        if i not in keep and used + len(lines[i]) < limit * 0.4:
            keep.add(i)
            used += len(lines[i]) + 1
    for i, line in enumerate(lines):
        if i not in keep and used + len(line) < limit:
            keep.add(i)
            used += len(line) + 1
    return "\n".join(lines[i] for i in sorted(keep))


def clean_page(html: str, url: str, site_domain: str, max_chars: int) -> PageData:
    soup = BeautifulSoup(html, "html.parser")
    links: Dict[str, str] = {}
    linkedin, raw_emails, mailto = [], set(), set()

    # Read links and emails BEFORE stripping navigation
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.lower().startswith("mailto:"):
            found = EMAIL_RE.findall(unquote(href[7:].split("?")[0]))
            mailto.update(e.lower() for e in found)
            continue
        try:
            full = urldefrag(urljoin(url, href))[0]
        except ValueError:
            continue
        label = " ".join(a.get_text(" ").split()) or a.get("aria-label", "")
        if "linkedin.com/" in full:
            box = a
            while box.parent is not None and len(" ".join(box.parent.get_text(" ").split())) <= 160:
                box = box.parent
            entry = f"{full} | near: {' '.join(box.get_text(' ').split())[:160] or label}"
            if entry not in linkedin:
                linkedin.append(entry)
        elif full.startswith(("http://", "https://")):
            links.setdefault(full, label[:80])
    for tag in soup.select("[data-cfemail]"):
        raw_emails.add(_decode_cfemail(tag["data-cfemail"]).lower())

    for tag in soup(["script", "style", "svg", "noscript", "iframe", "canvas", "video", "audio",
                     "template", "nav", "form", "button", "select"]):
        tag.decompose()
    for tag in soup.find_all(True):
        if tag.decomposed or tag.name in ("html", "body", "main"):
            continue
        ident = " ".join(tag.get("class") or []) + " " + (tag.get("id") or "")
        if NOISE_RE.search(ident) and len(tag.get_text()) < 1500:
            tag.decompose()
    for heading in soup.find_all(["h1", "h2", "h3"]):
        heading.string = "## " + heading.get_text(" ", strip=True)

    lines, seen = [], set()
    for raw in soup.get_text("\n").splitlines():
        line = " ".join(raw.split())
        if len(line) < 2 or (len(line) > 60 and line in seen):
            continue
        seen.add(line)
        lines.append(line)

    visible = " ".join(lines)
    raw_emails.update(e.lower() for e in EMAIL_RE.findall(visible))
    for local, rest in OBFUSCATED_RE.findall(visible):
        raw_emails.add(f"{local}@{re.sub(r'[^a-zA-Z0-9-]+dot[^a-zA-Z0-9-]+', '.', rest)}".lower())
    emails = {e for e in raw_emails | mailto
              if EMAIL_RE.fullmatch(e) and _valid_email(e, site_domain, e in mailto)}
    return PageData(url, _trim(lines, max_chars), emails, linkedin, links)
