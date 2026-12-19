"""Legal thresholds, procedure type, tax-ID validity and the contracts frame used by the metrics."""
import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.text_utils import normalize

# ── Thresholds (Law 4412/2016 Art. 118, as amended by Law 4782/2021) ─────────────
# Direct-award ceilings net of VAT, and gross (24% VAT) as Diavgeia usually reports them.
VAT = 0.24
DIRECT_AWARD_NET = {"supplies_services": 30_000.0, "works": 60_000.0}
WORKS_TYPES = {"Έργα", "Μελέτες", "Τεχνικές ή λοιπές συναφείς υπηρεσίες"}
SMALL_PURCHASE_NET = 2_500.0      # Art. 117A: below this, almost no procedure
KIMDIS_MIN = 2_500.0              # awards from this amount must be in ΚΗΜΔΗΣ

# Greek national elections (T2) and changes of government (T3)
ELECTIONS = [date for date in pd.to_datetime(["2019-07-07", "2023-05-21", "2023-06-25"])]
GOVERNMENT_CHANGES = [date for date in pd.to_datetime(["2019-07-08", "2023-06-26"])]


def ceilings(assignment_type: str) -> Dict[str, float]:
    """Net and gross direct-award ceilings for a contract type."""
    net = DIRECT_AWARD_NET["works" if assignment_type in WORKS_TYPES else "supplies_services"]
    return {"net": net, "gross": round(net * (1 + VAT), 2)}


# ── Procedure type (P1) ───────────────────────────────────────────────────────────
# Order matters: "κατακύρωση ... με απευθείας ανάθεση" is a direct award, not a tender.
PROCEDURE_PATTERNS = [
    ("negotiated", r"διαπραγματευσ|αρθρ(?:ο|ου) 32\b"),
    ("direct", r"απ\W{0,3}ευε?θειας|αρθρ(?:ο|ου) 118\b|\bαπευθ\b|ερευνα\w* αγορας|αναθεσ\w* (?:\w+ ){0,3}προσκλησ\w* υποβολης προσφορ"),
    ("framework", r"εκτελεστικ\w* συμβασ|συμφωνι\w* πλαισι"),
    ("competitive", r"διαγων|ανοικτ\w* διαδικασ|συνοπτικ|κατακυρωσ|διακηρυξ|προκηρυξ|δημοπρα[στ]|εσηδησ"),
]


def classify_procedure(subject: str) -> str:
    """'negotiated', 'direct', 'framework', 'competitive', or 'unknown' when the subject does not say."""
    text = normalize(subject).replace("’", "'")
    for procedure, pattern in PROCEDURE_PATTERNS:
        if re.search(pattern, text):
            return procedure
    return "unknown"


# ── Tax ID (S12) ──────────────────────────────────────────────────────────────────
def valid_afm(afm: str) -> bool:
    """Greek ΑΦΜ check digit: weighted sum of the first 8 digits (weights 2^8..2^1), mod 11, mod 10."""
    if not re.fullmatch(r"\d{9}", afm) or afm == "000000000":
        return False
    total = sum(int(d) * 2 ** (8 - i) for i, d in enumerate(afm[:8]))
    return total % 11 % 10 == int(afm[8])


def amount_warnings(df: pd.DataFrame) -> pd.Series:
    """Amounts that are an identifier typed into the amount field: a contractor's ΑΦΜ or the CPV code."""
    afms = {int(a) for row in df["afms"] for a in row if a.isdigit()}
    cpv = pd.to_numeric(df["cpv"].str.replace("-", "").str[:8], errors="coerce")
    whole = df["amount"].where(df["amount"] == df["amount"].round())
    warnings = pd.Series("", index=df.index)
    warnings[whole.isin(afms) & (whole > 0)] = "Το ποσό είναι ΑΦΜ αναδόχου: πιθανό λάθος καταχώρισης."
    warnings[(whole == cpv) & (whole > 0)] = "Το ποσό είναι ο κωδικός CPV της σύμβασης: πιθανό λάθος καταχώρισης."
    return warnings


# ── Frame ─────────────────────────────────────────────────────────────────────────
def _timestamp(value) -> Optional[pd.Timestamp]:
    if value in (None, ""):
        return None
    if isinstance(value, str) and value.isdigit():
        value = int(value)
    if isinstance(value, (int, float)):
        return pd.Timestamp(datetime.fromtimestamp(value / 1000, tz=timezone.utc)).tz_localize(None)
    return pd.Timestamp(str(value)[:10])


def _split(value) -> List[str]:
    return [v.strip() for v in str(value or "").split(",") if v.strip()]


def build_frame(contracts: List[Dict[str, Any]]) -> pd.DataFrame:
    """One row per published contract with the columns the metrics use."""
    rows = []
    for c in contracts:
        if c.get("status") == "REVOKED":
            continue
        afms = _split(c.get("contractor_afm"))
        cpvs = [code.split("-")[0] for code in _split(c.get("cpv"))]
        units = _split(c.get("unit_ids"))
        signers = _split(c.get("signer_ids"))
        atype = c.get("assignment_type") or ""
        limit = ceilings(atype)
        currency = c.get("currency") or "EUR"
        rows.append({
            "id": c["id"],
            "issue": _timestamp(c.get("date")),
            "publish": _timestamp(c.get("publish_date")),
            "amount": float(c.get("budget") or 0) if currency == "EUR" else np.nan,
            "afms": afms,
            "afm": afms[0] if afms else "",
            "n_afm": len(afms),
            "contractor": c.get("contractor") or "",
            "organization": c.get("organization") or "",
            "unit": units[0] if units else (c.get("organization") or ""),
            "signer": signers[0] if signers else "",
            "cpv": cpvs[0] if cpvs else "",
            "atype": atype,
            "works": atype in WORKS_TYPES,
            "ceiling_net": limit["net"],
            "ceiling_gross": limit["gross"],
            "subject": c.get("description") or "",
            # A Δ.2.2 decision is the award at the end of a tender; Δ.1 states its procedure in the subject
            "procedure": "competitive" if c.get("decision_type") == "Δ.2.2" else classify_procedure(c.get("description") or ""),
            "adam": c.get("adam") or "",
            "related": _split(c.get("related_adas")),
            "related_payment": _timestamp(c.get("related_payment_date")),
            "related_commitment": _timestamp(c.get("related_commitment_date")),
            "corrected": bool(c.get("corrected")),
            "company_start_date": c.get("company_start_date") or "",
            "profiles": json.loads(c["company_profiles"]) if c.get("company_profiles") else None,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["issue"] = pd.to_datetime(df["issue"])
    df["publish"] = pd.to_datetime(df["publish"])
    df["related_payment"] = pd.to_datetime(df["related_payment"])
    df["related_commitment"] = pd.to_datetime(df["related_commitment"])
    df["cpv_div"] = df["cpv"].str[:2]
    df["cpv_grp"] = df["cpv"].str[:3]
    df["cpv_cls"] = df["cpv"].str[:4]
    df["cpv_cat"] = df["cpv"].str[:5]
    df["year"] = df["issue"].dt.year
    # Without a tender: stated in the subject, or the subject is silent and the amount within the ceiling
    df["direct"] = df["procedure"].isin(["direct", "negotiated"]) | (
        (df["procedure"] == "unknown") & (df["amount"] <= df["ceiling_gross"]))
    return df.reset_index(drop=True)
