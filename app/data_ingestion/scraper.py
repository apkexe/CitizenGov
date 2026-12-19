"""Diavgeia client: search and parse contract-award decisions."""
import json
import logging
import time
from datetime import date, timedelta
from functools import lru_cache
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import requests

from app.config import SAMPLE_CONTRACTS_PATH
from app.text_utils import normalize, starts_a_word

logger = logging.getLogger(__name__)

DIAVGEIA_ADVANCED_URL = "https://diavgeia.gov.gr/opendata/search/advanced.json"

ORG_ID_TO_LABEL = {
    "6": "Υπουργείο Εθνικής Άμυνας",
    "15": "Υπουργείο Οικονομικών",
    "100054486": "Υπουργείο Ψηφιακής Διακυβέρνησης",
    "100054489": "Υπουργείο Προστασίας του Πολίτη",
    "100054492": "Υπουργείο Εσωτερικών",
    "100056663": "Υπουργείο Μετανάστευσης και Ασύλου",
    "100081880": "Υπουργείο Παιδείας, Θρησκευμάτων και Αθλητισμού",
}

# First match wins. Words in almost every subject ("υπηρεσία", "απόφαση") are left out.
CATEGORY_KEYWORDS = [
    ("IT Services", [
        "software", "hardware", "server", "web", "computer", "information technolog",
        "πληροφορικ", "πληροφοριακ", "λογισμικ", "ψηφιακ", "ηλεκτρονικ", "διαδικτ",
        "υπολογιστ", "τεχνολογ", "πλατφόρμ", "μηχανογρ",
    ]),
    ("Construction", [
        "construct", "build", "renovat", "road",
        "κατασκευ", "οικοδομ", "ανακαίνισ", "οδοποι",
        "γέφυρα", "κτίριο", "κτηρι", "ασφαλτ", "δρόμο",
    ]),
    ("Consulting", [
        "consult", "study", "audit", "advis",
        "σύμβουλ", "μελέτ",
        "νομικ", "λογιστικ", "δαπάν", "πίστωσ", "δέσμευσ",
        "έγκρισ", "διάθεσ",
    ]),
    ("Supplies", [
        "supply", "purchase", "procure", "equipment",
        "προμήθ", "εξοπλισμ", "αγορ", "προϊόν",
        "ανταλλακτικ", "υλικ", "τρόφιμ", "καύσιμ", "φάρμακ",
    ]),
    ("Maintenance", [
        "maintenance", "clean", "waste", "repair",
        "συντήρ", "καθαρ", "απορριμμ", "επισκευ",
        "αποκατάστασ", "φωτισμ",
    ]),
    ("Education & Events", [
        "event", "festival", "ceremony", "conference",
        "εκδήλωσ", "φεστιβάλ", "συνέδρι", "γιορτ", "αγών",
        "αθλητ", "σχολικ", "παιδεί", "εκπαίδ",
    ]),
    ("Budget Commitments", [
        "ανάληψη", "υποχρέωσ", "κράτησ",
        "ανακλητικ", "πολυετ", "βεβαίωσ",
    ]),
]
DEFAULT_CATEGORY = "Public Expenditure"
CATEGORIES = [name for name, _ in CATEGORY_KEYWORDS] + [DEFAULT_CATEGORY]


def _infer_category(description: str) -> str:
    text = normalize(description)
    for category, keywords in CATEGORY_KEYWORDS:
        if starts_a_word(text, keywords):
            return category
    return DEFAULT_CATEGORY


def parse_decision(decision: Dict[str, Any]) -> Dict[str, Any]:
    """A Δ.1 or Δ.2.2 decision as a contract. `person` may be a list, null or one blank object;
    `awardAmount`, `cpv` and `relatedDecisions` may be null; Δ.2.2 has no `cpv` or `assignmentType`."""
    extra = decision["extraFieldValues"]
    award = extra["awardAmount"] or {}
    persons = extra["person"] or []
    if isinstance(persons, dict):
        persons = [persons]
    persons = [p for p in persons if p["afm"].strip()]   # a blank entry names no contractor
    subject = decision["subject"].replace("\n", " ")
    return {
        "id": decision["ada"],
        "decision_type": decision["decisionTypeId"],
        "contractor": (", ".join(p.get("name", "") for p in persons) or "Unknown").replace("\n", " "),
        "contractor_afm": ",".join(p["afm"].strip() for p in persons),
        "budget": float(award.get("amount") or 0),
        "currency": award.get("currency") or "EUR",
        "date": decision["issueDate"],
        "description": subject,
        "organization": ORG_ID_TO_LABEL[decision["organizationId"]],
        "category": _infer_category(subject),
        # lists are comma-joined: ChromaDB stores scalars only
        "cpv": ",".join(extra.get("cpv") or []),
        "assignment_type": extra.get("assignmentType", ""),
        "unit_ids": ",".join(decision["unitIds"]),
        "signer_ids": ",".join(decision["signerIds"]),
        "publish_date": decision["publishTimestamp"],
        "adam": extra.get("adam") or "",
        "related_adas": ",".join(r["relatedDecisionsADA"].strip() for r in extra["relatedDecisions"] or []),
        "corrected": bool(decision["correctedVersionId"]),
        "status": decision["status"],
    }


AWARD_TYPES = ("Δ.1", "Δ.2.2")      # direct assignments and tender award decisions (κατακύρωση)
DECISION_URL = "https://diavgeia.gov.gr/opendata/decisions/{ada}.json"
DECISION_TYPES_URL = "https://diavgeia.gov.gr/opendata/types.json"
DECISION_PAGE = "https://diavgeia.gov.gr/decision/view/{ada}"
PAGE_SIZE = 500                     # the API maximum
WINDOW_DAYS = 180                   # the API returns nothing for longer issueDate ranges,
                                    # and only the last 6 months without one
REQUEST_PAUSE = 0.2                 # seconds; Diavgeia drops connections under bursts


def _get(url: str, params: Optional[dict] = None) -> Optional[Dict[str, Any]]:
    """A JSON document, None on 404; rate limits (429) are waited out."""
    while True:
        response = requests.get(url, params=params, timeout=60)
        if response.status_code == 404:
            return None
        if response.status_code != 429:
            response.raise_for_status()
            return response.json()
        time.sleep(int(response.headers.get("Retry-After", 5)))


def search_decisions(query: str, since: date, until: date, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Up to `limit` decisions (all if None) matching the query, newest first."""
    decisions: List[Dict[str, Any]] = []
    stop = until
    while stop >= since and (limit is None or len(decisions) < limit):
        start = max(since, stop - timedelta(days=WINDOW_DAYS - 1))
        windowed = f"{query} AND issueDate:[DT({start}T00:00:00) TO DT({stop}T23:59:59)]"
        page = 0
        while limit is None or len(decisions) < limit:
            batch = _get(DIAVGEIA_ADVANCED_URL, {"q": windowed, "size": PAGE_SIZE, "page": page, "sort": "recent"})["decisions"]
            decisions += batch
            if len(batch) < PAGE_SIZE:
                break
            page += 1
        stop = start - timedelta(days=1)
    return decisions[:limit]


def fetch_awards(org_uid: str, since: date, until: date, limit: int) -> List[Dict[str, Any]]:
    types = ",".join(f'"{t}"' for t in AWARD_TYPES)
    return search_decisions(f'organizationUid:"{org_uid}" AND decisionTypeUid:[{types}]', since, until, limit)


def fetch_pair_decisions(signer_uid: str, afm: str, since: date, until: date) -> List[Dict[str, Any]]:
    """Every decision of any type that this official signed for this recipient ΑΦΜ."""
    return search_decisions(f'signerUid:"{signer_uid}" AND receiverAFM:"{afm}"', since, until)


def latest_versions(decisions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One decision per ADA: search can return a decision and its correction; the latest is in force."""
    latest: Dict[str, Dict[str, Any]] = {}
    for d in decisions:
        if d["ada"] not in latest or d["publishTimestamp"] > latest[d["ada"]]["publishTimestamp"]:
            latest[d["ada"]] = d
    return list(latest.values())


@lru_cache(maxsize=None)
def decision_type_labels() -> Dict[str, str]:
    return {t["uid"]: t["label"] for t in _get(DECISION_TYPES_URL)["decisionTypes"]}


@lru_cache(maxsize=None)
def fetch_decision(ada: str) -> Optional[Dict[str, Any]]:
    return _get(DECISION_URL.format(ada=quote(ada)))


def add_related_dates(contracts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The earliest linked payment (Β.2.2) and commitment (Β.1.3) dates of each contract."""
    adas = sorted({ada for c in contracts for ada in c.get("related_adas", "").split(",") if ada})
    related_of = {}
    for ada in adas:
        related_of[ada] = fetch_decision(ada)
        time.sleep(REQUEST_PAUSE)
    for c in contracts:
        for ada in filter(None, c.get("related_adas", "").split(",")):
            related = related_of[ada]
            if related is None:
                continue
            field = {"Β.2.2": "related_payment_date", "Β.1.3": "related_commitment_date"}.get(related["decisionTypeId"])
            if field and (not c.get(field) or related["issueDate"] < c[field]):
                c[field] = related["issueDate"]
    return contracts


def load_sample_contracts() -> List[Dict[str, Any]]:
    with open(SAMPLE_CONTRACTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)
