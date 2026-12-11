"""
Repair script: looks up every cached decision on Diavgeia to fix its organization,
recomputes categories, and keeps the existing AI audit results.
Does NOT re-run the expensive LLM audits.

Usage:
    python scripts/repair_cache.py              # ~0.3s per cached decision (~15 min for 3,284)
    python scripts/repair_cache.py --offline    # Only recompute categories, no Diavgeia calls
    python scripts/repair_cache.py --reingest   # Also re-ingest into ChromaDB
"""
import argparse
import json
import logging
import os
import sys
import time
from collections import Counter
from urllib.parse import quote

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.data_ingestion.scraper import ORG_ID_TO_LABEL, _infer_category

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("repair_cache")

CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audited_contracts_cache.json")
DECISION_URL = "https://diavgeia.gov.gr/opendata/decisions/{ada}.json"


def fetch_ada_to_org_mapping(adas):
    """Look up each cached decision by its ADA and record its organizationId.
    (Searching instead would miss older decisions: search results are newest-first.)"""
    ada_to_org = {}
    for i, ada in enumerate(adas, 1):
        try:
            response = requests.get(DECISION_URL.format(ada=quote(ada)), timeout=30)
            response.raise_for_status()
            ada_to_org[ada] = str(response.json().get("organizationId", ""))
        except Exception as e:
            logger.warning(f"Lookup failed for {ada}: {e}")
        if i % 100 == 0:
            logger.info(f"Looked up {i}/{len(adas)} decisions")
        time.sleep(0.2)
    return ada_to_org


def main():
    parser = argparse.ArgumentParser(description="Repair cached contracts")
    parser.add_argument("--reingest", action="store_true",
                        help="Also re-ingest into ChromaDB after repair")
    parser.add_argument("--offline", action="store_true",
                        help="Skip the Diavgeia re-fetch; only recompute categories")
    args = parser.parse_args()

    if not os.path.exists(CACHE_PATH):
        logger.error(f"No cache at {CACHE_PATH}. Nothing to repair.")
        return

    with open(CACHE_PATH, "r", encoding="utf-8") as f:
        contracts = json.load(f)
    logger.info(f"Loaded {len(contracts)} contracts from cache.")

    # Step 1: Re-fetch org mapping from Diavgeia
    ada_to_org = {}
    if not args.offline:
        ada_to_org = fetch_ada_to_org_mapping([c["id"] for c in contracts])
        logger.info(f"Built mapping for {len(ada_to_org)} ADAs.")

    # Step 2: Fix organization and re-categorize
    fixed_org = 0
    fixed_cat = 0
    for c in contracts:
        org_label = ORG_ID_TO_LABEL.get(ada_to_org.get(c.get("id", ""), ""))
        if org_label and org_label != c.get("organization"):
            c["organization"] = org_label
            fixed_org += 1

        new_cat = _infer_category(c.get("description", ""))
        if c.get("category") != new_cat:
            c["category"] = new_cat
            fixed_cat += 1

    logger.info(f"Fixed {fixed_org} organizations, {fixed_cat} categories.")

    # Step 3: Save repaired cache
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(contracts, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved repaired cache to {CACHE_PATH}")

    # Step 4: Optionally re-ingest
    if args.reingest:
        from app.data_ingestion.embeddings import VectorStore
        logger.info("Re-ingesting into ChromaDB...")
        vs = VectorStore()
        vs.ingest_contracts(contracts)
        logger.info("Re-ingestion complete.")

    # Print summary
    logger.info(f"Risk distribution: {dict(Counter(c.get('risk_level', 'Low') for c in contracts))}")
    logger.info(f"Organization distribution: {dict(Counter(c.get('organization', 'Unknown') for c in contracts))}")
    logger.info(f"Category distribution: {dict(Counter(c.get('category', '?') for c in contracts))}")


if __name__ == "__main__":
    main()
