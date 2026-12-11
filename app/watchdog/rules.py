"""
Module B, Task 1: Rule Definition
Basic rule engine computing averages and flagging anomalous contracts.
"""
import logging
from typing import List, Dict, Any

from app.config import ANOMALY_MULTIPLIER
from app.data_ingestion.scraper import DEFAULT_CATEGORY

logger = logging.getLogger(__name__)

# Mean budget per category over the 3,284 cached Δ.1 decisions
# (scripts/audited_contracts_cache.json), rounded to €100.
# Used as fallback when evaluating small batches (e.g. single contracts from n8n).
# Keys must match app.data_ingestion.scraper.CATEGORIES.
BASELINE_AVERAGES = {
    "IT Services": 150200,
    "Construction": 50900,
    "Consulting": 36100,
    "Supplies": 7500,
    "Maintenance": 14500,
    "Education & Events": 1900,
    "Budget Commitments": 1300,  # only 6 contracts: the €10,000 floor below dominates
    "Public Expenditure": 20700,
}

# A contract is compared with the other contracts of its category in the same batch
# only if there are at least this many of them; otherwise with BASELINE_AVERAGES.
MIN_PEERS = 4


def evaluate_rules(contracts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Flags contracts whose budget exceeds their category average by a given
    multiplier (e.g. 300%). The average excludes the contract itself, so an
    outlier cannot hide by inflating its own benchmark.
    Updates the contract dict in-place with preliminary risk levels.
    """
    if not contracts:
        return []

    category_totals = {}
    category_counts = {}
    for c in contracts:
        cat = c.get("category") or DEFAULT_CATEGORY
        category_totals[cat] = category_totals.get(cat, 0) + float(c.get("budget", 0))
        category_counts[cat] = category_counts.get(cat, 0) + 1

    flagged_count = 0
    for c in contracts:
        cat = c.get("category") or DEFAULT_CATEGORY
        budget = float(c.get("budget", 0))

        peers = category_counts[cat] - 1
        if peers >= MIN_PEERS:
            avg = (category_totals[cat] - budget) / peers
            benchmark = f"average of the other {peers} {cat} contracts"
        else:
            avg = BASELINE_AVERAGES.get(cat, 0)
            benchmark = f"historical {cat} average"

        # Default baseline
        c["risk_level"] = "Low"
        c["risk_summary"] = "Within standard budget expectations."

        # Anomaly rule: Budget is X times higher than average AND budget > 10000
        if avg > 0 and budget > (avg * ANOMALY_MULTIPLIER) and budget > 10000:
            c["risk_level"] = "Medium"  # The LLM will escalate this to High if warranted
            c["risk_summary"] = f"Rule Flag: Budget (€{budget:,.0f}) is {budget/avg:.1f}x higher than the {benchmark} (€{avg:,.0f}). Sent to AI Watchdog for review."
            flagged_count += 1

    logger.info(f"Rule engine flagged {flagged_count} of {len(contracts)} contracts for AI auditing.")
    return contracts
