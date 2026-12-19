"""
Fetch each ministry's latest awards (Δ.1, Δ.2.2) since --since, up to --per-ministry, and run the pipeline.

Usage:
    python scripts/fetch_diavgeia.py --per-ministry 9000 --since 2019-01-01 --save-cache
    python scripts/fetch_diavgeia.py --per-ministry 8                 # quick test, ~56 awards
    python scripts/fetch_diavgeia.py --per-ministry 8 --mode api      # POST them to the API in one batch
    python scripts/fetch_diavgeia.py --from-cache                     # re-ingest the cached contracts
    python scripts/fetch_diavgeia.py --from-raw awards.jsonl          # ingest raw decisions saved with --raw-out
    python scripts/fetch_diavgeia.py --mock                           # the 10 sample contracts
"""
import argparse
import gzip
import json
import logging
import os
import sys
from datetime import date

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.data_ingestion.embeddings import VectorStore
from app.data_ingestion.enrich import enrich
from app.data_ingestion.scraper import (
    ORG_ID_TO_LABEL, fetch_awards, latest_versions, load_sample_contracts, parse_decision,
)
from app.risk import assess
from app.watchdog.agent import audit_contracts

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("fetch_diavgeia")

BACKEND_URL = "http://localhost:8001/api/ingest/decisions"
CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audited_contracts_cache.json.gz")
AUDIT_CHUNK = 200


def fetch_balanced(per_ministry: int, since: date, raw_out: str = "") -> list:
    """Each ministry's most recent award decisions (raw) since `since`, at most `per_ministry` each."""
    decisions = []
    for org_uid, label in ORG_ID_TO_LABEL.items():
        batch = fetch_awards(org_uid, since, date.today(), per_ministry)
        logger.info(f"{label}: {len(batch)} awards")
        decisions += batch
    if raw_out:
        with open(raw_out, "w", encoding="utf-8") as out:
            out.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in decisions)
    return decisions


def load_cache() -> list:
    with gzip.open(CACHE_PATH, "rt", encoding="utf-8") as f:
        return json.load(f)


def save_cache(contracts: list):
    with gzip.open(CACHE_PATH, "wt", encoding="utf-8") as f:
        json.dump(contracts, f, ensure_ascii=False)
    logger.info(f"Cached {len(contracts)} audited contracts to {CACHE_PATH}")


def ingest_direct(contracts: list, keep_cache: bool = False):
    """Enrich, score, audit and store new contracts, in chunks so a rerun continues where it stopped."""
    vs = VectorStore()
    stored = vs.list_contracts()
    stored_ids = {c["id"] for c in stored}
    new = [c for c in contracts if c["id"] not in stored_ids]
    logger.info(f"{len(new)} new contracts ({len(contracts) - len(new)} already stored).")

    new = enrich(new)
    new = assess(new, history=stored)
    escalated = sum(c.get("risk_level") == "Medium" for c in new)
    logger.info(f"Risk metrics: {escalated} of {len(new)} contracts go to the AI audit.")

    for start in range(0, len(new), AUDIT_CHUNK):
        chunk = audit_contracts(new[start:start + AUDIT_CHUNK])
        vs.ingest_contracts(chunk)
        logger.info(f"Stored {min(start + AUDIT_CHUNK, len(new))}/{len(new)}")
    if keep_cache:
        save_cache(vs.list_contracts())


def ingest_via_api(decisions: list):
    """POST the raw decisions to the FastAPI backend in one batch, as the n8n workflow does."""
    response = requests.post(BACKEND_URL, json=decisions, timeout=60)
    response.raise_for_status()
    logger.info(response.json()["message"])


def main():
    parser = argparse.ArgumentParser(description="CitizenGov Diavgeia fetcher")
    parser.add_argument("--mode", choices=["direct", "api"], default="direct",
                        help="'direct' runs the pipeline here, 'api' POSTs to the FastAPI backend")
    parser.add_argument("--per-ministry", type=int, default=8, help="most recent awards per ministry (default 8)")
    parser.add_argument("--since", type=date.fromisoformat, default=date(2019, 1, 1),
                        help="oldest issue date to fetch (default 2019-01-01, when the current ministries begin)")
    parser.add_argument("--raw-out", default="", help="also save the raw Diavgeia decisions as JSON lines")
    parser.add_argument("--from-raw", default="", help="use raw decisions saved earlier with --raw-out instead of fetching")
    parser.add_argument("--mock", action="store_true", help="use the sample contracts instead of Diavgeia")
    parser.add_argument("--from-cache", action="store_true", help="store the cached contracts, without fetching or auditing")
    parser.add_argument("--save-cache", action="store_true",
                        help=f"afterwards, replace {os.path.basename(CACHE_PATH)} with everything stored (direct mode)")
    args = parser.parse_args()

    if args.from_cache:
        contracts = load_cache()
        logger.info(f"Loaded {len(contracts)} contracts from {CACHE_PATH}")
        VectorStore().ingest_contracts(contracts)
        return
    if args.mock:
        ingest_direct(load_sample_contracts())
        return
    if args.from_raw:
        with open(args.from_raw, encoding="utf-8") as f:
            decisions = [json.loads(line) for line in f]
    else:
        decisions = fetch_balanced(args.per_ministry, args.since, args.raw_out)
    logger.info(f"Fetched {len(decisions)} award decisions.")
    if args.mode == "direct":
        ingest_direct([parse_decision(d) for d in latest_versions(decisions)], keep_cache=args.save_cache)
    else:
        ingest_via_api(decisions)


if __name__ == "__main__":
    main()
