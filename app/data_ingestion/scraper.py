"""
Module A, Task 1: API Scraper
Fetches public procurement contracts from Diavgeia API or uses local mock data.
"""
import json
import logging
from typing import List, Dict, Any
import requests

from app.config import SAMPLE_CONTRACTS_PATH
from app.text_utils import normalize, starts_a_word

logger = logging.getLogger(__name__)

DIAVGEIA_ADVANCED_URL = "https://diavgeia.gov.gr/opendata/search/advanced.json"

# Diavgeia returns only a numeric organizationId, so we map it to a label ourselves.
ORG_ID_TO_LABEL = {
    "6": "Υπουργείο Εθνικής Άμυνας",
    "15": "Υπουργείο Οικονομικών",
    "100054486": "Υπουργείο Ψηφιακής Διακυβέρνησης",
    "100054489": "Υπουργείο Προστασίας του Πολίτη",
    "100054492": "Υπουργείο Εσωτερικών",
    "100056663": "Υπουργείο Μετανάστευσης και Ασύλου",
    "100081880": "Υπουργείο Παιδείας, Θρησκευμάτων και Αθλητισμού",
}

# Checked in order; the first category with a keyword at the start of a word wins.
# Generic words such as "υπηρεσία" (service/agency) or "απόφαση" (decision) are left out: they
# appear in almost every decision and would swallow the specific categories.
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
    """Rule-based categorization supporting both English and Greek keywords."""
    text = normalize(description)
    for category, keywords in CATEGORY_KEYWORDS:
        if starts_a_word(text, keywords):
            return category
    return DEFAULT_CATEGORY


def parse_decision(decision: Dict[str, Any], decision_text: str = "") -> Dict[str, Any]:
    """Turn one Diavgeia decision object into a CitizenGov contract dict."""
    extra = decision.get("extraFieldValues") or {}

    # Budget: Δ.1 uses awardAmount, Β types use amountWithTaxes/amountWithVAT
    award = extra.get("awardAmount") or {}
    budget = award.get("amount", 0) if isinstance(award, dict) else 0
    if not budget:
        budget = extra.get("amountWithTaxes", 0)
    if not budget:
        vat_obj = extra.get("amountWithVAT") or {}
        budget = vat_obj.get("amount", 0) if isinstance(vat_obj, dict) else 0

    # Contractor: Δ.1 uses person[] array, Β types use sponsorName
    persons = extra.get("person") or []
    names = [p.get("name") for p in persons if isinstance(p, dict) and p.get("name")]
    contractor = ", ".join(names) or extra.get("sponsorName") or "Unknown"

    org_id = str(decision.get("organizationId", ""))
    organization = ORG_ID_TO_LABEL.get(org_id) or decision.get("organizationLabel") or "Unknown"

    subject = (decision.get("subject") or "").replace("\n", " ")
    return {
        "id": decision.get("ada", ""),
        "contractor": contractor.replace("\n", " "),
        "budget": float(budget or 0),
        "date": decision.get("issueDate", ""),
        "description": f"{subject} | {decision_text[:500]}" if decision_text else subject,
        "organization": organization.replace("\n", " "),
        "category": _infer_category(subject),
    }


def fetch_contracts(use_mock_data: bool = True) -> List[Dict[str, Any]]:
    """
    Fetches contract data.
    If use_mock_data is true, loads from local JSON.
    Otherwise fetches the 50 most recent Δ.1 decisions of the monitored ministries.
    """
    if use_mock_data:
        logger.info(f"Loading mock contracts from {SAMPLE_CONTRACTS_PATH}")
        try:
            with open(SAMPLE_CONTRACTS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load mock data: {e}")
            return []

    # Real Diavgeia advanced search – same query as the n8n workflow
    org_uids = ",".join(f'"{uid}"' for uid in ORG_ID_TO_LABEL)
    query = f'organizationUid:[{org_uids}] AND decisionTypeUid:"Δ.1"'
    logger.info("Fetching contracts from Diavgeia advanced search API...")

    try:
        response = requests.get(DIAVGEIA_ADVANCED_URL, params={"q": query, "size": 50, "sort": "recent"}, timeout=30)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        logger.error(f"API request failed: {e}")
        logger.info("Falling back to mock data...")
        return fetch_contracts(use_mock_data=True)

    # The advanced endpoint returns "decisions", basic returns "decisionResultList"
    decisions = data.get("decisions") or data.get("decisionResultList") or []
    contracts = []
    for decision in decisions:
        try:
            contracts.append(parse_decision(decision))
        except Exception as e:
            logger.warning(f"Failed to parse document {decision.get('ada')}: {e}")
    return contracts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    contracts = fetch_contracts(use_mock_data=True)
    print(f"Loaded {len(contracts)} contracts.")
    print(json.dumps(contracts[0], indent=2, ensure_ascii=False))
