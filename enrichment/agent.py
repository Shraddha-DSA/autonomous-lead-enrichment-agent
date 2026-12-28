"""LangGraph agent for one domain.

open_home -> plan -> crawl -> (goals missing? plan again) -> extract -> search
The LLM chooses which links to open, by ID only, so it cannot invent URLs.
"""
import logging
import re
from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, START, StateGraph

from .cleaner import PageData, clean_page, normalize_linkedin
from .config import Settings
from .crawler import SiteSession, bare_host, rank_candidates, same_site
from .llm import Gemini
from .models import CostMetrics, CrawlPlan, Intelligence, Leader, SearchPeople, SiteExtraction
from .search import SearchClient, has_words, is_profile, mentions_company, profile_matches

log = logging.getLogger("lead_agent")


class State(TypedDict, total=False):
    domain: str
    session: SiteSession
    cost: CostMetrics  # mutated in place so it survives a timeout
    site: str
    base_url: str
    pages: List[PageData]
    links: Dict[str, str]
    visited: set
    queue: List[str]
    round: int
    intelligence: Intelligence
    errors: List[str]


def missing_goals(pages: List[PageData]) -> List[str]:
    text = "\n".join(p.text for p in pages)
    urls = " ".join(p.url.lower() for p in pages)
    goals = []
    if not re.search(r"about|company|who-we-are", urls):
        goals.append("company overview (about page)")
    if not re.search(r"founder|\bCEO\b|\bCTO\b|chief \w+ officer", text, re.I):
        goals.append("founders and leadership names")
    if not any(p.emails for p in pages):
        goals.append("public contact emails (contact, legal or privacy page)")
    if "pricing" not in urls:
        goals.append("target customers (pricing page)")
    return goals


class Agent:
    def __init__(self, settings: Settings, llm: Gemini, search: SearchClient = None):
        self.settings, self.llm, self.search = settings, llm, search
        graph = StateGraph(State)
        for name in ("open_home", "plan", "crawl", "extract", "enrich"):
            graph.add_node(name, getattr(self, f"_{name}"))
        graph.add_edge(START, "open_home")
        graph.add_conditional_edges("open_home", lambda s: "plan" if s["pages"] else END, ["plan", END])
        graph.add_edge("plan", "crawl")
        graph.add_conditional_edges("crawl", self._next, ["plan", "extract"])
        graph.add_edge("extract", "enrich")
        graph.add_edge("enrich", END)
        self.graph = graph.compile()

    async def run(self, domain: str, session: SiteSession, cost: CostMetrics, progress: dict) -> dict:
        """Run the graph, keeping the latest state in `progress` in case of timeout or crash."""
        state: State = {"domain": domain, "session": session, "cost": cost,
                        "pages": [], "errors": [], "round": 0}
        async for snapshot in self.graph.astream(state, stream_mode="values"):
            progress.update(snapshot)
        return progress

    # ---- crawling ----
    async def _visit(self, state: State, url: str, pages: list, links: dict) -> bool:
        found, reason = await state["session"].fetch(url)
        if not found:
            log.warning("[%s] skip %s: %s", state["domain"], url, reason)
            return False
        html, final = found
        final = final.split("#")[0].rstrip("/")
        site = state.get("site")
        if site and not same_site(final, site):
            return False
        if any(p.url == final for p in pages):
            return False
        page = clean_page(html, final, site or bare_host(final), self.settings.max_chars_per_page)
        pages.append(page)
        links.update(page.links)
        return True

    async def _open_home(self, state: State) -> dict:
        domain, pages, links, errors = state["domain"], [], {}, list(state["errors"])
        session = state["session"]
        variants = [domain] if "://" in domain else [
            f"https://{domain}", f"https://www.{domain}", f"http://{domain}"]
        for url in variants:
            await session.load_robots(url)
            if await self._visit(state, url, pages, links):
                break
        if not pages:
            errors.append("Homepage blocked, timed out or unreachable.")
            return {"pages": [], "errors": errors}
        site = bare_host(pages[0].url)  # follows redirects such as a rebrand
        return {"pages": pages, "links": links, "site": site, "base_url": pages[0].url,
                "visited": {pages[0].url}, "errors": errors}

    async def _plan(self, state: State) -> dict:
        slots = self.settings.max_pages - len(state["pages"])
        candidates = rank_candidates(state["links"], state["base_url"], state["site"], state["visited"])
        if slots <= 0 or not candidates:
            return {"queue": [], "round": state["round"] + 1}
        take = min(slots, 4)
        goals = missing_goals(state["pages"])
        listing = "\n".join(f"{i}: {url} [{label}]" for i, (url, label) in enumerate(candidates))
        queue = []
        try:
            plan = await self.llm.generate(
                f"Company website: {state['site']}\nStill missing: {', '.join(goals) or 'nothing'}\n"
                f"Pick up to {take} link IDs most likely to provide it.\n\nLINKS:\n{listing}",
                CrawlPlan, state["cost"])
            queue = [candidates[i][0] for i in dict.fromkeys(plan.link_ids) if 0 <= i < len(candidates)]
        except Exception as exc:
            log.warning("[%s] planner failed, using heuristics: %s", state["domain"], type(exc).__name__)
        return {"queue": (queue or [u for u, _ in candidates])[:take], "round": state["round"] + 1}

    async def _crawl(self, state: State) -> dict:
        pages, links, visited = list(state["pages"]), dict(state["links"]), set(state["visited"])
        for url in state["queue"]:
            if len(pages) >= self.settings.max_pages:
                break
            visited.add(url)
            await self._visit(state, url, pages, links)
        return {"pages": pages, "links": links, "visited": visited}

    def _next(self, state: State) -> str:
        more = (state["round"] < self.settings.agent_rounds and state["queue"]
                and len(state["pages"]) < self.settings.max_pages and missing_goals(state["pages"]))
        return "plan" if more else "extract"

    # ---- extraction ----
    def _content(self, pages: List[PageData]) -> str:
        """Share the total budget between pages and drop lines repeated across pages."""
        per_page = self.settings.max_chars_total // len(pages)
        seen, sections = set(), []
        for page in pages:
            lines = [ln for ln in page.text.splitlines() if len(ln) <= 40 or ln not in seen]
            seen.update(lines)
            sections.append(f"=== PAGE: {page.url} ===\n" + "\n".join(lines)[:per_page])
        return "\n\n".join(sections)

    async def _extract(self, state: State) -> dict:
        pages = state["pages"]
        links = list(dict.fromkeys(x for p in pages for x in p.linkedin))[:40]
        content = self._content(pages)
        emails = sorted(set().union(*(p.emails for p in pages)))
        try:
            data = await self.llm.generate(
                f"Target domain: {state['domain']}\nLinkedIn links found:\n" + ("\n".join(links) or "none")
                + f"\n\n--- WEBSITE CONTENT ---\n{content}", SiteExtraction, state["cost"])
        except Exception as exc:
            log.error("[%s] extraction failed: %s", state["domain"], str(exc)[:200])
            empty = Intelligence(company_name=state["domain"].split(".")[0], company_overview="",
                                 target_audience_icp="", contact_points=emails,
                                 key_leadership=[], data_confidence_score=0)
            return {"intelligence": empty,
                    "errors": state["errors"] + [f"LLM extraction failed: {type(exc).__name__}"]}

        # Keep only names and URLs that really appear on the site
        everything = "\n".join(p.text for p in pages) + "\n" + "\n".join(links)
        on_site = {normalize_linkedin(x.split(" | ")[0]) for x in links}
        leaders = {}
        for person in data.key_leadership:
            if not has_words(everything, person.name):
                continue
            url = person.linkedin_url
            if url and not (is_profile(url) and normalize_linkedin(url) in on_site):
                url = None
            evidence = next((p.url for p in pages if has_words(p.text, person.name)), None)
            leaders.setdefault(person.name.lower(), Leader(
                name=person.name, role=person.role, linkedin_url=url, evidence_url=evidence))
        info = Intelligence(
            company_name=data.company_name, company_overview=data.company_overview,
            target_audience_icp=data.target_audience_icp, contact_points=emails,
            key_leadership=list(leaders.values()),
            data_confidence_score=min(1.0, max(0.0, data.data_confidence_score)))
        return {"intelligence": info}

    # ---- external search ----
    async def _enrich(self, state: State) -> dict:
        info = state["intelligence"].model_copy(deep=True)
        if self.search and info.company_overview:
            try:
                await self._search_linkedin(state, info)
            except Exception as exc:
                log.warning("[%s] search step failed: %s", state["domain"], type(exc).__name__)
        info.data_confidence_score = self._score(info, state["pages"])
        return {"intelligence": info}

    async def _search_linkedin(self, state: State, info: Intelligence):
        cost, site, company = state["cost"], state["site"], info.company_name
        budget = self.settings.max_search_queries

        async def query(text: str):
            cost.search_queries += 1
            cost.estimated_search_cost_usd = round(
                cost.search_queries * self.settings.search_cost_per_query, 6)
            return await self.search.search(text)

        # 1. The website named fewer than two people: discover founders externally
        if len(info.key_leadership) < 2 and budget:
            hits = await query(f'"{company}" {site} founder CEO CTO LinkedIn')
            budget -= 1
            if hits:
                listing = "\n\n".join(f"URL: {h.url}\nTITLE: {h.title}\nTEXT: {h.snippet[:400]}" for h in hits)
                found = await self.llm.generate(
                    f"From these search results, list current founders and executives of {company} "
                    f"({site}). Skip former staff and other companies with similar names.\n\n{listing}",
                    SearchPeople, cost)
                known = {p.name.lower() for p in info.key_leadership}
                for person in found.people:
                    support = [h for h in hits if has_words(f"{h.title} {h.snippet}", person.name)
                               and mentions_company(f"{h.title} {h.snippet}", site, company)]
                    if not support or person.name.lower() in known:
                        continue
                    url = next((h.url for h in support if profile_matches(h, person.name, site, company)), None)
                    known.add(person.name.lower())
                    info.key_leadership.append(Leader(
                        name=person.name, role=person.role, linkedin_url=url,
                        source="search", evidence_url=url or support[0].url))

        # 2. Fill missing profile URLs, one query per person
        for person in info.key_leadership:
            if budget <= 0:
                break
            if person.linkedin_url:
                continue
            hits = await query(f'"{person.name}" {company} LinkedIn')
            budget -= 1
            match = next((h for h in hits if profile_matches(h, person.name, site, company)), None)
            if match:
                person.linkedin_url = match.url

    @staticmethod
    def _score(info: Intelligence, pages: List[PageData]) -> float:
        """60% measurable evidence, 40% the model's own estimate."""
        if not info.company_overview:
            return 0.1 if info.contact_points else 0.0
        people = info.key_leadership
        linked = sum(bool(p.linkedin_url) for p in people) / len(people) if people else 0
        on_site = any(p.source == "website" for p in people)
        evidence = (0.25 * bool(info.target_audience_icp) + 0.2 * min(len(pages), 4) / 4
                    + 0.15 * bool(info.contact_points) + (0.25 if on_site else 0.15 if people else 0)
                    + 0.15 * linked)
        return round(0.6 * evidence + 0.4 * info.data_confidence_score, 2)
