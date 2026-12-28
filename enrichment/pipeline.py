"""Bounded-concurrency batch runner with incremental saves and resume."""
import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Iterable, List

from .agent import Agent
from .config import Settings
from .crawler import BrowserManager, SiteSession
from .models import CostMetrics, EnrichmentResult

log = logging.getLogger("lead_agent")
DOMAIN_RE = re.compile(r"^[a-z0-9-]+(\.[a-z0-9-]+)+$")


def normalize_domains(raw: Iterable[str], allow_urls: bool = False) -> List[str]:
    """Lower-case, strip scheme/www/path and de-duplicate, keeping order."""
    out = {}
    for item in raw:
        value = item.strip()
        if not value or value.startswith("#") or value.lower() == "domain":
            continue
        if allow_urls and "://" in value:
            out[value] = None
            continue
        value = re.sub(r"^[a-z]+://", "", value.lower()).split("/")[0].removeprefix("www.")
        if DOMAIN_RE.match(value):
            out[value] = None
        else:
            log.warning("Ignoring invalid domain: %r", item)
    return list(out)


async def enrich_one(agent: Agent, manager: BrowserManager, settings: Settings,
                     domain: str) -> EnrichmentResult:
    started = time.monotonic()
    cost, progress = CostMetrics(model=settings.model), {}
    failure = None
    try:
        async with SiteSession(manager, settings) as session:
            await asyncio.wait_for(agent.run(domain, session, cost, progress), settings.domain_timeout_s)
    except asyncio.TimeoutError:
        failure = f"Domain exceeded {settings.domain_timeout_s}s."
    except Exception as exc:
        log.exception("[%s] failed", domain)
        failure = f"{type(exc).__name__}: {str(exc)[:200]}"

    info = progress.get("intelligence")
    pages = [p.url for p in progress.get("pages", [])]
    errors = list(progress.get("errors", [])) + ([failure] if failure else [])
    if info and info.company_overview:
        complete = info.key_leadership and info.contact_points and len(pages) > 1 and not errors
        status = "success" if complete else "partial"
    else:
        status = "partial" if pages else "failed"
    return EnrichmentResult(domain=domain, status=status, pages_crawled=pages, intelligence=info,
                            cost_metrics=cost, errors=errors,
                            duration_s=round(time.monotonic() - started, 1))


def load_results(path: Path) -> dict:
    """Latest record per domain from a JSONL file; a half-written line is skipped."""
    records = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                records[record["domain"]] = record
            except (ValueError, KeyError):
                continue
    return records


def write_json(path: Path, records: list):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


async def run_batch(domains: List[str], agent: Agent, settings: Settings,
                    output: str = "output.json", resume: bool = False) -> list:
    out_path = Path(output)
    log_path = out_path.with_suffix(".jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = load_results(log_path) if resume else {}
    if not resume:
        log_path.write_text("", encoding="utf-8")
    elif log_path.exists() and not log_path.read_text(encoding="utf-8").endswith("\n"):
        with log_path.open("a", encoding="utf-8") as f:
            f.write("\n")

    queue: asyncio.Queue = asyncio.Queue()
    for domain in domains:
        previous = records.get(domain)
        if not previous or previous["status"] == "failed" or previous.get("errors"):  # retry failures
            queue.put_nowait(domain)
    log.info("%d domain(s) to process, %d already done", queue.qsize(), len(domains) - queue.qsize())
    manager = BrowserManager()

    async def worker():
        while not queue.empty():
            domain = queue.get_nowait()
            log.info("[%s] started", domain)
            try:
                result = await enrich_one(agent, manager, settings, domain)
            except Exception as exc:
                result = EnrichmentResult(domain=domain, status="failed", errors=[str(exc)[:200]])
            records[domain] = result.model_dump()
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(records[domain], ensure_ascii=False) + "\n")
            cost = result.cost_metrics
            log.info("[%s] %s: %d pages, %s tokens, LLM $%s, %.1fs", domain, result.status,
                     len(result.pages_crawled), cost.total_tokens if cost else 0,
                     cost.estimated_llm_cost_usd if cost else None, result.duration_s)

    try:
        await asyncio.gather(*(worker() for _ in range(max(1, settings.concurrency))))
    finally:
        ordered = [records[d] for d in domains if d in records]
        write_json(out_path, ordered)
        await manager.close()
    return ordered


def summarize(records: list) -> str:
    costs = [r.get("cost_metrics") or {} for r in records]
    count = {s: sum(r["status"] == s for r in records) for s in ("success", "partial", "failed")}
    known = all(c.get("estimated_llm_cost_usd") is not None for c in costs if c.get("llm_calls"))
    llm = f"${sum(c.get('estimated_llm_cost_usd') or 0 for c in costs):.4f}" if known else "unknown price"
    return (f"{count['success']} success, {count['partial']} partial, {count['failed']} failed | "
            f"{sum(c.get('total_tokens', 0) for c in costs)} tokens | LLM {llm} | "
            f"{sum(c.get('search_queries', 0) for c in costs)} searches")
