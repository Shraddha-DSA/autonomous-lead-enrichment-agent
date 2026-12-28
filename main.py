import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

import httpx

from enrichment.agent import Agent
from enrichment.config import DEFAULT_DOMAINS, Settings
from enrichment.llm import Gemini
from enrichment.pipeline import normalize_domains, run_batch, summarize
from enrichment.search import SearchClient


async def run(args):
    settings = Settings()
    if args.concurrency:
        settings.concurrency = args.concurrency
    raw = list(args.domains)
    if args.file:  
        raw += [ln.split(",")[0] for ln in Path(args.file).read_text(encoding="utf-8-sig").splitlines()]
    domains = normalize_domains(raw or ([] if args.file else DEFAULT_DOMAINS))
    if not domains:
        sys.exit("No valid domains given.")
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        sys.exit("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")

    async with httpx.AsyncClient() as http:
        search = SearchClient.from_env(http)
        if not search:
            logging.warning("No TAVILY_API_KEY or SERPAPI_API_KEY: external LinkedIn search is off.")
        agent = Agent(settings, Gemini(settings), search)
        records = await run_batch(domains, agent, settings, args.output, args.resume)
    logging.info("%s | saved %s", summarize(records), args.output)


def main():
    parser = argparse.ArgumentParser(description="Autonomous lead enrichment agent (Gemini).")
    parser.add_argument("domains", nargs="*")
    parser.add_argument("--file", help="text or CSV file of domains")
    parser.add_argument("--output", default="output.json")
    parser.add_argument("--concurrency", type=int, help="domains processed in parallel")
    parser.add_argument("--resume", action="store_true", help="skip domains already done")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
