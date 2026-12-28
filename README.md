# Autonomous Lead Enrichment Agent (Gemini)

Takes company domains, browses their sites with headless Chromium, and returns a 2-sentence overview,
ICP, public emails, leadership with LinkedIn URLs, a confidence score, and token/cost metrics.

## Setup (Python 3.10+)
```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env                                 # add GEMINI_API_KEY (+ search key)
```

## Run
```bash
python main.py                                       # postman.com, supabase.com, vapi.ai
python main.py stripe.com linear.app
python main.py --file domains.csv --concurrency 5 --resume
python -m pytest -q                                  # offline tests, no API key needed
```
Output: `output.json`, plus `output.jsonl` written after every domain (used by `--resume`).

## How it works (LangGraph)
```
open_home -> plan -> crawl -> goals missing? --yes--> plan
                                   |no
                                extract -> LinkedIn search -> score
```
- **plan**: Gemini picks links by ID from the discovered list, so it cannot invent URLs.
  If it fails, a keyword ranking is used.
- **crawl**: JavaScript rendering, retries, bot-wall and soft-404 detection, robots.txt, private-host guard.
- **context**: scripts, styles, SVGs, navigation and cookie banners removed; leadership lines survive truncation.
- **extract**: JSON Schema structured output, validated with Pydantic.
- **search**: Tavily or SerpAPI finds founders the site does not list and missing profile URLs.

## Accuracy rules
- Emails come from the page itself, never from the model.
- Website people and LinkedIn URLs must appear in the crawled content.
- Search matches need the name in the result title and the company in the result.
  `source` and `evidence_url` show where each person came from. Check search results before outreach:
  they can be out of date.
- Confidence = 60% measured completeness + 40% model estimate.

## Scaling
- `CONCURRENCY` domains run in parallel on one browser; `LLM_CONCURRENCY` caps Gemini calls.
- 429/5xx errors back off and retry; each domain has a hard timeout; one failure never stops the batch.
- This is a single-process design. Beyond one machine, split the domain file between workers or put
  `enrich_one` behind a job queue and store results in a database.

## Cost
Prices are in `enrichment/config.py` and were taken from third-party trackers (Dec 2026).
Check Google's pricing page. Free-tier keys are not billed, so the figure is the paid-tier equivalent.
Search cost is 0 unless you set `SEARCH_COST_PER_QUERY`. Calls that return no response are not counted.

## Limitations
Heavy bot protection is detected and skipped, not bypassed. Emails or names inside images are not read.
