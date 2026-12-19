"""
The chat's operations: the model picks one and its parameters, and it runs on every contract,
so counts, sums and rankings are computed, never estimated.
"""
import json
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from app.data_ingestion.scraper import ORG_ID_TO_LABEL
from app.prompts.templates import format_date
from app.relations import is_political
from app.risk.features import build_frame
from app.text_utils import normalize

MAX_ROWS = 30
SEMANTIC_POOL = 300       # nearest contracts searched before the filters apply
MINISTRIES = sorted(ORG_ID_TO_LABEL.values())
PROCEDURES = ["direct", "negotiated", "framework", "competitive", "unknown"]
GROUPS = ["ministry", "contractor", "signer", "risk_level", "flag", "procedure", "decision_type", "category", "year", "month"]


def contracts_frame(contracts: List[Dict[str, Any]]) -> pd.DataFrame:
    """One row per award in force; procedure and no_tender as the risk metrics define them."""
    rows = []
    for c in contracts:
        if c["status"] == "REVOKED":
            continue
        signers = json.loads(c.get("signers") or "[]")    # none from the legacy endpoint
        rows.append({
            "id": c["id"],
            "date": pd.Timestamp(format_date(c["date"])),
            "ministry": c["organization"],
            "contractor": c["contractor"],
            "afm": c["contractor_afm"],
            "amount": float(c["budget"]),
            "risk_level": c["risk_level"],
            "flags": [f.strip() for f in c["risk_flags"].split(",") if f.strip()],
            "decision_type": c["decision_type"],
            "category": c["category"],
            "description": c["description"],
            "signers": [f"{s['last']} {s['first']} ({s['position']})" for s in signers],
            "political_signer": any(is_political(s["position"]) for s in signers),
            "risk_summary": c["risk_summary"],
            "risk_reasons": c["risk_reasons"],
            "amount_warning": c["amount_warning"],
        })
    procedure = build_frame(contracts)[["id", "procedure", "direct"]].rename(columns={"direct": "no_tender"})
    return pd.DataFrame(rows).merge(procedure, on="id")


FILTERS = {
    "ministry": {"type": "string", "enum": MINISTRIES},
    "risk_levels": {"type": "array", "items": {"type": "string", "enum": ["High", "Medium", "Low"]},
                    "description": "High and Medium are the AI audit's verdicts; every other contract is Low"},
    "flag": {"type": "string", "enum": ["N1", "C4", "A3c"],
             "description": "N1: supplier in the innermost core of the buyer-supplier network; "
                            "C4: anomalous award (isolation forest); A3c: probable splitting just under the direct-award ceiling"},
    "contractor": {"type": "string", "description": "part of the contractor's name, or its ΑΦΜ (tax id)"},
    "text": {"type": "string", "description": "word stems the subject must contain, e.g. 'καυσιμ'; accents and case are ignored"},
    "signer": {"type": "string", "description": "part of the name of the official who signed"},
    "political_signer": {"type": "boolean", "description": "signed by a minister, deputy minister or general/special secretary"},
    "amount_min": {"type": "number", "description": "euros"},
    "amount_max": {"type": "number", "description": "euros"},
    "date_from": {"type": "string", "description": "YYYY-MM-DD"},
    "date_to": {"type": "string", "description": "YYYY-MM-DD"},
    "procedure": {"type": "string", "enum": PROCEDURES,
                  "description": "competitive: tender award (Δ.2.2) or a subject naming a tender; "
                                 "direct/negotiated: no tender; unknown: the subject does not say"},
    "no_tender": {"type": "boolean",
                  "description": "awarded without a tender: a direct or negotiated award, or a subject that does not say "
                                 "and an amount within the direct-award ceiling"},
    "decision_type": {"type": "string", "enum": ["Δ.1", "Δ.2.2"], "description": "Δ.1 assignment, Δ.2.2 tender award"},
}


def contains(column: pd.Series, text: str) -> pd.Series:
    return column.map(normalize).str.contains(normalize(text), regex=False)


def apply_filters(df: pd.DataFrame, filters: Dict[str, Any]) -> pd.DataFrame:
    unknown = set(filters) - set(FILTERS)
    if unknown:
        raise ValueError(f"unknown filters {sorted(unknown)}; use {sorted(FILTERS)}")
    keep = pd.Series(True, index=df.index)
    for name, value in filters.items():
        if name == "ministry":
            keep &= df["ministry"] == value
        elif name == "risk_levels":
            keep &= df["risk_level"].isin(value)
        elif name == "flag":
            keep &= df["flags"].map(lambda flags: value in flags)
        elif name == "contractor":
            keep &= contains(df["contractor"], value) | df["afm"].str.contains(value.strip(), regex=False)
        elif name == "text":
            keep &= contains(df["description"], value)
        elif name == "signer":
            keep &= df["signers"].map(lambda names: any(normalize(value) in normalize(n) for n in names))
        elif name == "political_signer":
            keep &= df["political_signer"] == value
        elif name == "amount_min":
            keep &= df["amount"] >= value
        elif name == "amount_max":
            keep &= df["amount"] <= value
        elif name == "date_from":
            keep &= df["date"] >= pd.Timestamp(value)
        elif name == "date_to":
            keep &= df["date"] <= pd.Timestamp(value)
        else:   # procedure, no_tender, decision_type
            keep &= df[name] == value
    return df[keep]


def brief(row: pd.Series) -> Dict[str, Any]:
    warning = {"amount_warning": row["amount_warning"]} if row["amount_warning"] else {}
    return {"id": row["id"], "date": row["date"].date().isoformat(), "ministry": row["ministry"],
            "contractor": row["contractor"], "amount": row["amount"], **warning, "risk_level": row["risk_level"],
            "flags": row["flags"], "procedure": row["procedure"], "subject": row["description"][:200]}


def totals(found: pd.DataFrame) -> Dict[str, Any]:
    """The total amount, and the same without amounts flagged as data-entry errors."""
    flagged = found[found["amount_warning"] != ""].drop_duplicates("id")
    return {"total_amount": round(found.drop_duplicates("id")["amount"].sum(), 2),
            "total_amount_without_flagged": round(found.drop_duplicates("id")["amount"].sum() - flagged["amount"].sum(), 2),
            "flagged_amounts": [{"id": r["id"], "amount": r["amount"], "warning": r["amount_warning"]} for _, r in flagged.iterrows()]}


class ContractTools:
    """The operations the chat model can call, over one table of contracts."""

    def __init__(self, df: pd.DataFrame, semantic_search: Callable[[str, int], List[str]]):
        self.df = df
        self.semantic_search = semantic_search     # (query, n) -> contract ids, nearest first

    def find_contracts(self, filters: Optional[dict] = None, sort_by: str = "amount", limit: int = 10) -> dict:
        found = apply_filters(self.df, filters or {})
        top = found.sort_values(sort_by, ascending=False).head(min(limit, MAX_ROWS))
        return {"matching": len(found), **totals(found), "shown": len(top), "contracts": [brief(r) for _, r in top.iterrows()]}

    def summarize(self, group_by: str, filters: Optional[dict] = None, order_by: str = "count", limit: int = 10) -> dict:
        found = apply_filters(self.df, filters or {})
        if group_by == "contractor":
            found = found[found["afm"] != ""]
            key = found["afm"]
        elif group_by in ("signer", "flag"):
            found = found.explode(group_by + "s").dropna(subset=[group_by + "s"])
            key = found[group_by + "s"]
        elif group_by in ("year", "month"):
            key = found["date"].dt.strftime("%Y" if group_by == "year" else "%Y-%m")
        else:
            key = found[group_by]
        clean = found["amount"].where(found["amount_warning"] == "", 0)
        groups = found.assign(clean=clean).groupby(key).agg(
            count=("id", "nunique"), amount=("amount", "sum"), amount_without_flagged=("clean", "sum"),
            contractor=("contractor", "first"))
        groups = groups.sort_values(order_by, ascending=False)
        rows = [{"group": f"{g['contractor']} (ΑΦΜ {name})" if group_by == "contractor" else name,
                 "count": int(g["count"]), "amount": round(g["amount"], 2),
                 "amount_without_flagged": round(g["amount_without_flagged"], 2)}
                for name, g in groups.head(min(limit, MAX_ROWS)).iterrows()]
        return {"matching_contracts": found["id"].nunique(), "groups": len(groups), "top": rows,
                "flagged_amounts": totals(found)["flagged_amounts"]}

    def get_contracts(self, ids: List[str]) -> dict:
        found = self.df[self.df["id"].isin(ids)]
        return {"contracts": [{**brief(r), "subject": r["description"], "afm": r["afm"], "signers": r["signers"],
                               "decision_type": r["decision_type"], "risk_summary": r["risk_summary"],
                               "risk_reasons": r["risk_reasons"]} for _, r in found.iterrows()],
                "not_found": sorted(set(ids) - set(found["id"]))}

    def search_topic(self, query: str, filters: Optional[dict] = None, limit: int = 10) -> dict:
        known = set(self.df["id"])            # revoked decisions are stored but not in the table
        pool = self.df.set_index("id").loc[[i for i in self.semantic_search(query, SEMANTIC_POOL) if i in known]].reset_index()
        found = apply_filters(pool, filters or {}).head(min(limit, MAX_ROWS))
        return {"note": f"the {len(found)} contracts closest in meaning among the {SEMANTIC_POOL} nearest; "
                        "not a complete list - use find_contracts with `text` to count",
                "contracts": [brief(r) for _, r in found.iterrows()]}

    def run(self, name: str, arguments: dict) -> dict:
        """Run one tool call. The model's arguments can be wrong: it gets the error back and retries."""
        operation = {"find_contracts": self.find_contracts, "summarize": self.summarize,
                     "get_contracts": self.get_contracts, "search_topic": self.search_topic}.get(name)
        if operation is None:
            return {"error": f"unknown tool {name}"}
        try:
            return operation(**arguments)
        except (KeyError, ValueError, TypeError) as e:
            return {"error": f"{type(e).__name__}: {e}"}


FILTER_SCHEMA = {"type": "object", "properties": FILTERS, "additionalProperties": False}
LIMIT = {"type": "integer", "minimum": 1, "maximum": MAX_ROWS}

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "find_contracts",
        "description": "Count the contracts matching the filters, sum their amounts, and list the top ones.",
        "parameters": {"type": "object", "properties": {
            "filters": FILTER_SCHEMA,
            "sort_by": {"type": "string", "enum": ["amount", "date"]},
            "limit": LIMIT,
        }},
    }},
    {"type": "function", "function": {
        "name": "summarize",
        "description": "Group the contracts matching the filters and give each group's count and total amount, "
                       "largest first (e.g. per ministry, top contractors, per signer, per month).",
        "parameters": {"type": "object", "properties": {
            "group_by": {"type": "string", "enum": GROUPS},
            "filters": FILTER_SCHEMA,
            "order_by": {"type": "string", "enum": ["count", "amount"]},
            "limit": LIMIT,
        }, "required": ["group_by"]},
    }},
    {"type": "function", "function": {
        "name": "get_contracts",
        "description": "Everything known about contracts by their ΑΔΑ (Diavgeia id): subject, signers, the AI audit's reasoning, the risk reasons.",
        "parameters": {"type": "object", "properties": {
            "ids": {"type": "array", "items": {"type": "string"}},
        }, "required": ["ids"]},
    }},
    {"type": "function", "function": {
        "name": "search_topic",
        "description": "Contracts closest in meaning to a description, when the words of the subject are not known. "
                       "Examples only: it does not count.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "filters": FILTER_SCHEMA,
            "limit": LIMIT,
        }, "required": ["query"]},
    }},
]


def coverage(df: pd.DataFrame) -> str:
    """What the data covers, per ministry, for the system prompt."""
    lines = [f"- {m}: {len(g):,} awards, {g['date'].min():%Y-%m-%d} to {g['date'].max():%Y-%m-%d}"
             for m, g in df.groupby("ministry")]
    return "\n".join(lines)
