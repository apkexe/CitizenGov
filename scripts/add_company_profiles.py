"""
Store every stored contractor's ΓΕΜΗ profile on its contracts, then in the cache. About 12 hours
at 8 requests per minute; the political leadership's vendors go first. Rerunnable: stored ΑΦΜ are skipped.

Usage:
    python scripts/add_company_profiles.py
"""
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import config
from app.data_ingestion.embeddings import VectorStore
from app.data_ingestion.gemi import apply_profiles, company_profile, contract_afms
from app.relations import company_profiles, signed_awards, vendor_signer_pairs
from scripts.fetch_diavgeia import save_cache

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("add_company_profiles")

CHUNK = 40      # lookups between saves


def priority(contracts: list) -> list:
    """Every contractor ΑΦΜ: the political leadership's vendors first, then by awarded value."""
    pairs = vendor_signer_pairs(signed_awards(contracts))
    political = pairs[pairs["political"]].groupby("afm")["total"].sum().sort_values(ascending=False).index
    by_value = pairs.groupby("afm")["total"].sum().sort_values(ascending=False).index
    unsigned = sorted({a for c in contracts for a in contract_afms(c)} - set(by_value))
    return list(dict.fromkeys([*political, *by_value, *unsigned]))


def save(vs: VectorStore, contracts: list, profiles: dict, looked_up: set):
    """Store the profiles on the contracts of the ΑΦΜ just looked up, once all their contractors are known."""
    ready = [apply_profiles(c, profiles) for c in contracts
             if set(contract_afms(c)) & looked_up and all(a in profiles for a in contract_afms(c))]
    for start in range(0, len(ready), 500):
        chunk = ready[start:start + 500]
        vs.collection.update(ids=[c["id"] for c in chunk], metadatas=[
            {k: c[k] for k in ("company_profiles", "company_start_date") if k in c} for c in chunk])
    return len(ready)


def main():
    if not config.GEMI_API_KEY:
        sys.exit("Set GEMI_API_KEY in .env first.")
    vs = VectorStore()
    contracts = vs.list_contracts()
    profiles = company_profiles(contracts)
    todo = [a for a in priority(contracts) if a not in profiles]
    logger.info(f"{len(profiles)} contractors already stored, {len(todo)} to look up "
                f"(~{len(todo) * 7.5 / 3600:.1f} hours).")

    for start in range(0, len(todo), CHUNK):
        chunk = todo[start:start + CHUNK]
        profiles.update({a: company_profile(a) for a in chunk})
        stored = save(vs, contracts, profiles, set(chunk))
        found = sum(profiles[a]["found"] for a in chunk)
        logger.info(f"{start + len(chunk)}/{len(todo)} looked up ({found}/{len(chunk)} registered companies); "
                    f"{stored} contracts updated.")
    save_cache(vs.list_contracts())


if __name__ == "__main__":
    main()
