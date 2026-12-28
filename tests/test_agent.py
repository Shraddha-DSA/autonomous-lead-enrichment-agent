import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from google.genai import errors

from enrichment.agent import Agent
from enrichment.cleaner import clean_page
from enrichment.config import Settings
from enrichment.llm import Gemini
from enrichment.models import CostMetrics, CrawlPlan
from enrichment.pipeline import normalize_domains, run_batch
from enrichment.search import Hit, profile_matches

FILLER = "<p>Acme builds tools for developers who ship backend applications every day.</p>" * 4
SITE = {
    "/": f"<nav><a href='/about'>About us</a><a href='/pricing'>Pricing</a><a href='/gone'>Team</a></nav>"
         f"<h1>Acme</h1>{FILLER}",
    
    "/about": f"<div id=r></div>{FILLER}<script>document.getElementById('r').innerHTML="
              "'<h2>Ada Lovelace</h2><p>Co-Founder and CEO</p>"
              "<a href=\"https://www.linkedin.com/in/ada\">LinkedIn</a>"
              "<p>sales [at] acme [dot] io</p>'</script>",
    "/pricing": f"<h2>Plans for teams</h2>{FILLER}<a href='mailto:support@acme.io'>Email</a>",
}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = SITE.get(self.path)
        self.send_response(200 if body else 404)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(f"<html><title>Acme</title><body>{body or 'nope'}</body></html>".encode())

    def log_message(self, *args):
        pass


class FakeModels:
    def __init__(self, failures=0):
        self.failures = failures

    async def generate_content(self, model, contents, config):
        if self.failures:
            self.failures -= 1
            raise errors.APIError(503, {"error": {"message": "busy"}})
        fields = config.response_json_schema["properties"]
        if "link_ids" in fields:
            data = {"link_ids": [0, 1, 2, 999]}
        elif "people" in fields:
            data = {"people": [{"name": "Grace Hopper", "role": "CTO", "linkedin_url": None},
                               {"name": "Invented Person", "role": "CEO", "linkedin_url": None}]}
        else:
            data = {"company_name": "Acme", "company_overview": "Acme builds tools. Teams use them.",
                    "target_audience_icp": "Backend developers", "data_confidence_score": 0.8,
                    "key_leadership": [
                        {"name": "Ada Lovelace", "role": "CEO",
                         "linkedin_url": "https://www.linkedin.com/in/ada"},
                        {"name": "Made Up", "role": "COO", "linkedin_url": None}]}
        usage = SimpleNamespace(prompt_token_count=1000, candidates_token_count=100,
                                thoughts_token_count=0, cached_content_token_count=0)
        return SimpleNamespace(text=json.dumps(data), usage_metadata=usage)


def fake_gemini(settings, **kw):
    return Gemini(settings, client=SimpleNamespace(aio=SimpleNamespace(models=FakeModels(**kw))))


class FakeSearch:
    async def search(self, query):
        return [Hit("https://linkedin.com/in/grace", "Grace Hopper - CTO - Acme", "Grace Hopper at Acme")]


@pytest.fixture
def site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_end_to_end_and_one_failure_does_not_stop_the_batch(site, tmp_path):
    settings = Settings(allow_private_hosts=True, page_timeout_ms=8000, search_cost_per_query=0.01)
    agent = Agent(settings, fake_gemini(settings), FakeSearch())
    out = tmp_path / "out.json"
    dead = "http://127.0.0.1:1"
    bad, good = asyncio.run(run_batch([dead, site], agent, settings, str(out)))

    assert bad["status"] == "failed" and bad["errors"]
    assert good["status"] == "success", good
    info = good["intelligence"]
    # off-domain plain-text address is ignored on this mock host; the mailto link is kept
    assert info["contact_points"] == ["support@acme.io"]
    people = {p["name"]: p for p in info["key_leadership"]}
    assert set(people) == {"Ada Lovelace", "Grace Hopper"}  # hallucinated names dropped
    assert people["Grace Hopper"]["source"] == "search"
    assert people["Ada Lovelace"]["linkedin_url"].endswith("/in/ada")
    cost = good["cost_metrics"]
    assert cost["total_tokens"] == 1100 * cost["llm_calls"]
    assert cost["estimated_llm_cost_usd"] > 0 and cost["search_queries"] == 1
    assert len(good["pages_crawled"]) == 3  # JS page rendered, 404 skipped
    assert json.loads(out.read_text())[1]["domain"] == site

    again = asyncio.run(run_batch([site], agent, settings, str(out), resume=True))
    assert again[0]["cost_metrics"] == cost


def test_retries_transient_llm_errors(monkeypatch):
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda s: real_sleep(0))
    settings, cost = Settings(), CostMetrics(model="x")
    plan = asyncio.run(fake_gemini(settings, failures=2).generate("p", CrawlPlan, cost))
    assert plan.link_ids and cost.llm_calls == 1


def test_cleaner_emails_and_long_pages():
    html = ("<body><p>" + "filler text line</p><p>" * 500 + "Jo Bloggs, Founder</p>"
            "<p>sales [at] acme [dot] com you@example.com</p></body>")
    page = clean_page(html, "https://acme.com", "acme.com", 2000)
    assert "Jo Bloggs, Founder" in page.text and len(page.text) <= 2000
    assert page.emails == {"sales@acme.com"}


def test_domain_cleanup_and_profile_matching():
    assert normalize_domains(["https://www.Vapi.ai/x", "vapi.ai", "bad domain"]) == ["vapi.ai"]
    hit = Hit("https://linkedin.com/in/x", "Jo Li - Acme", "")
    assert profile_matches(hit, "Jo Li", "acme.com", "Acme")
    assert not profile_matches(hit, "Jo Lin", "acme.com", "Acme")
    assert not profile_matches(hit, "Jo Li", "other.com", "Other")
