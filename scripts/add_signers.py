"""
Add the signing officials to stored contracts that lack them, and to the cache.

Usage:
    python scripts/add_signers.py
"""
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.data_ingestion.embeddings import VectorStore
from app.data_ingestion.signers import add_signers
from scripts.fetch_diavgeia import load_cache, save_cache

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("add_signers")


def main():
    vs = VectorStore()
    missing = [c for c in vs.list_contracts() if not c.get("signers")]
    add_signers(missing)
    for start in range(0, len(missing), 500):
        chunk = missing[start:start + 500]
        vs.collection.update(ids=[c["id"] for c in chunk], metadatas=[{"signers": c["signers"]} for c in chunk])
    logger.info(f"Added signers to {len(missing)} stored contracts.")

    signers = {c["id"]: c["signers"] for c in missing}
    cached = load_cache()
    for c in cached:
        c["signers"] = c.get("signers") or signers[c["id"]]
    save_cache(cached)


if __name__ == "__main__":
    main()
