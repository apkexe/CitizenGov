"""Risk assessment: the selected metrics and the rule that sends a contract to the AI audit (see eval/README.md)."""
from typing import Any, Dict, Iterable, List

import pandas as pd

from app.risk.features import amount_warnings, build_frame
from app.risk.metrics import METRICS, score_contracts

SELECTED_METRICS: List[str] = ["N1", "C4", "A3c"]


def escalated(scores: pd.DataFrame) -> pd.Series:
    """Supplier in the network core (N1) with an anomalous award (C4): 47.5% precision on held-out
    Mexican sanctions; or a project split under the direct-award ceiling (A3c)."""
    supplier_risk = (scores["N1"] >= 0.5) & (scores["C4"] >= 1)
    splitting = scores["A3c"] >= 1
    return supplier_risk | splitting


def assess(contracts: List[Dict[str, Any]], history: Iterable[Dict[str, Any]] = ()) -> List[Dict[str, Any]]:
    """Score `contracts` against `history` in place; escalated ones get risk_level "Medium" for the audit."""
    new_ids = {c["id"] for c in contracts}
    corpus = [h for h in history if h["id"] not in new_ids] + list(contracts)
    df = build_frame(corpus)
    if df.empty:
        return contracts
    scores = score_contracts(df, SELECTED_METRICS)
    scores["escalated"] = escalated(scores)
    by_id = scores.assign(id=df["id"], amount_warning=amount_warnings(df)).set_index("id")
    for c in contracts:
        if c["id"] not in by_id.index:      # revoked decisions are not scored
            continue
        row = by_id.loc[c["id"]]
        c["risk_score"] = int((row[SELECTED_METRICS] >= 0.5).sum())
        c["risk_flags"] = row["flags"]
        c["risk_reasons"] = row["reasons"]
        c["risk_level"] = "Medium" if row["escalated"] else "Low"
        c["risk_summary"] = row["reasons"] or "No red flags among the selected metrics."
        c["amount_warning"] = row["amount_warning"]
    return contracts


__all__ = ["assess", "amount_warnings", "escalated", "METRICS", "SELECTED_METRICS", "build_frame", "score_contracts"]
