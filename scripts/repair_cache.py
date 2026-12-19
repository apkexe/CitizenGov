"""
Refresh the cached contracts' Diavgeia fields, categories and linked dates; AI audit results are kept.

Usage:
    python scripts/repair_cache.py              # one Diavgeia request per cached decision
    python scripts/repair_cache.py --offline    # only recompute categories
    python scripts/repair_cache.py --reingest   # also store the repaired contracts in ChromaDB
"""
import argparse
import logging
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fetch_diavgeia import load_cache, save_cache

from app.data_ingestion.embeddings import VectorStore
from app.data_ingestion.gemi import add_company_start_dates
from app.data_ingestion.scraper import _infer_category, add_related_dates, fetch_decision, parse_decision

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("repair_cache")

REFETCHED_FIELDS = ["decision_type", "organization", "contractor", "contractor_afm", "budget", "currency", "cpv",
                    "assignment_type", "unit_ids", "signer_ids", "publish_date", "adam", "related_adas",
                    "corrected", "status"]


def main():
    parser = argparse.ArgumentParser(description="Repair cached contracts")
    parser.add_argument("--reingest", action="store_true", help="also store the repaired contracts in ChromaDB")
    parser.add_argument("--offline", action="store_true", help="skip the Diavgeia re-fetch; only recompute categories")
    args = parser.parse_args()

    contracts = load_cache()
    logger.info(f"Loaded {len(contracts)} contracts from cache.")
    if not args.offline:
        for i, c in enumerate(contracts, 1):
            fresh = parse_decision(fetch_decision(c["id"]))
            c.update({field: fresh[field] for field in REFETCHED_FIELDS})
            if i % 500 == 0:
                logger.info(f"Re-fetched {i}/{len(contracts)} decisions")
        contracts = add_related_dates(contracts)
    for c in contracts:
        c["category"] = _infer_category(c["description"])
    contracts = add_company_start_dates(contracts)
    save_cache(contracts)

    if args.reingest:
        VectorStore().ingest_contracts(contracts)
        logger.info("Re-ingestion complete.")
    logger.info(f"Organizations: {dict(Counter(c['organization'] for c in contracts))}")
    logger.info(f"Categories: {dict(Counter(c['category'] for c in contracts))}")


if __name__ == "__main__":
    main()
