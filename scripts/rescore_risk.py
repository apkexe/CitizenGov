"""
Recompute the risk metrics and amount warnings of every stored contract, in the store and the cache.
AI audit verdicts are kept.

Usage:
    python scripts/rescore_risk.py
"""
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.data_ingestion.embeddings import VectorStore
from app.risk import SELECTED_METRICS, amount_warnings, build_frame, escalated, score_contracts
from scripts.fetch_diavgeia import load_cache, save_cache

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("rescore_risk")


def main():
    vs = VectorStore()
    contracts = vs.list_contracts()
    df = build_frame(contracts)
    scores = score_contracts(df, SELECTED_METRICS)
    scores["escalated"] = escalated(scores)
    by_id = scores.assign(id=df["id"], amount_warning=amount_warnings(df)).set_index("id")

    ids, metadatas = [], []
    for c in contracts:
        if c["id"] not in by_id.index:
            continue
        row = by_id.loc[c["id"]]
        ids.append(c["id"])
        metadatas.append({"risk_score": int((row[SELECTED_METRICS] >= 0.5).sum()),
                          "risk_flags": row["flags"],
                          "risk_reasons": row["reasons"],
                          "risk_escalated": bool(row["escalated"]),
                          "amount_warning": row["amount_warning"]})
    for start in range(0, len(ids), 500):
        vs.collection.update(ids=ids[start:start + 500], metadatas=metadatas[start:start + 500])
    rescored = dict(zip(ids, metadatas))
    save_cache([{**c, **rescored.get(c["id"], {})} for c in load_cache()])
    logger.info(f"Rescored {len(ids)} contracts: {int(scores['escalated'].sum())} meet the AI-audit gate, "
                f"{int((scores['A3c'] >= 1).sum())} look like a project split at the ceiling.")


if __name__ == "__main__":
    main()
