"""
RAG Query Analyzer – extracts structured filters from natural language queries.
Uses keyword/regex matching only (no LLM calls).
"""
import re
from typing import Dict, Any, Optional

from app.text_utils import normalize, starts_a_word

# Ministry mappings: keyword stem -> full canonical name as stored in ChromaDB.
# Stems match at the start of a word, accent- and case-insensitively.
_ORGANIZATION_MAP = {
    # Ministry of National Defence
    "defence": "Υπουργείο Εθνικής Άμυνας",
    "defense": "Υπουργείο Εθνικής Άμυνας",
    "military": "Υπουργείο Εθνικής Άμυνας",
    "αμυν": "Υπουργείο Εθνικής Άμυνας",
    "στρατι": "Υπουργείο Εθνικής Άμυνας",  # στρατιωτικός, στρατιά – not στρατηγική (strategy)
    "στρατο": "Υπουργείο Εθνικής Άμυνας",  # στρατός, στρατόπεδο
    # Ministry of Finance
    "finance": "Υπουργείο Οικονομικών",
    "economy": "Υπουργείο Οικονομικών",
    "οικονομικ": "Υπουργείο Οικονομικών",
    # Ministry of Digital Governance
    "digital": "Υπουργείο Ψηφιακής Διακυβέρνησης",
    "ψηφιακ": "Υπουργείο Ψηφιακής Διακυβέρνησης",
    "διακυβερνησ": "Υπουργείο Ψηφιακής Διακυβέρνησης",
    # Ministry of Citizen Protection
    "citizen protection": "Υπουργείο Προστασίας του Πολίτη",
    "police": "Υπουργείο Προστασίας του Πολίτη",
    "προστασ": "Υπουργείο Προστασίας του Πολίτη",
    "αστυνομ": "Υπουργείο Προστασίας του Πολίτη",
    "πολιτη": "Υπουργείο Προστασίας του Πολίτη",
    # Ministry of Interior
    "interior": "Υπουργείο Εσωτερικών",
    "εσωτερικ": "Υπουργείο Εσωτερικών",
    # Ministry of Migration and Asylum
    "migration": "Υπουργείο Μετανάστευσης και Ασύλου",
    "asylum": "Υπουργείο Μετανάστευσης και Ασύλου",
    "μεταναστ": "Υπουργείο Μετανάστευσης και Ασύλου",
    "ασυλ": "Υπουργείο Μετανάστευσης και Ασύλου",
    # Ministry of Education
    "education": "Υπουργείο Παιδείας, Θρησκευμάτων και Αθλητισμού",
    "school": "Υπουργείο Παιδείας, Θρησκευμάτων και Αθλητισμού",
    "παιδει": "Υπουργείο Παιδείας, Θρησκευμάτων και Αθλητισμού",
    "εκπαιδ": "Υπουργείο Παιδείας, Θρησκευμάτων και Αθλητισμού",
    "σχολ": "Υπουργείο Παιδείας, Θρησκευμάτων και Αθλητισμού",
}

# Risk level patterns, matched against the accent-stripped lowercase query.
_RISK_PATTERNS = [
    ("Low", [r"low risk", r"\bsafe\b", r"χαμηλ\w* (?:ρισκ|(?:επι)?κινδυν)"]),
    ("Medium", [r"medium risk", r"moderate", r"μεσαι\w* (?:ρισκ|(?:επι)?κινδυν)", r"μετρι\w* (?:ρισκ|(?:επι)?κινδυν)"]),
    ("High", [
        r"high risk", r"risky", r"flagged", r"suspicious", r"dangerous", r"fraud",
        r"υψηλ\w* (?:ρισκ|(?:επι)?κινδυν)", r"επικινδυν", r"υποπτ", r"απατ", r"παρανομ",
        r"παρατυπ", r"επισημαν", r"ανωμαλ",
    ]),
]

# "Risk" without a level ("which contracts present a risk?") means the flagged ones.
_RISK_ANY = r"\brisk|κινδυν|ρισκ"
FLAGGED_LEVELS = ["High", "Medium"]

# A Diavgeia decision ID (ADA), e.g. "ΨΩΟΛ46ΜΤΛΒ-3Ψ0" or "9ΚΔΥΗ-ΟΝ4".
_ADA = re.compile(r"\b[0-9Α-ΩA-Z]{4,10}-[0-9Α-ΩA-Z]{3}\b")

# Budget patterns. A number may use Greek (1.250.000,50) or English (1,250,000.50) separators.
_AMOUNT = r"(\d[\d,.]*)\s*(million|thousand|k|m)?\b"
_BUDGET_RANGE = re.compile(r"between\D*?" + _AMOUNT + r"\D*?and\D*?" + _AMOUNT)
_BUDGET_MIN = re.compile(r"(?:over|above|more than|greater than|exceeding|>)\D*?" + _AMOUNT)
_BUDGET_MAX = re.compile(r"(?:under|below|less than|up to|<)\D*?" + _AMOUNT)


def _parse_number(text: str) -> float:
    """Parse '1.250.000', '1,250,000', '1.250.000,50', '1,250,000.50', '1.5' or '1,5'."""
    text = text.strip(".,")
    if "," in text and "." in text:
        # Whichever separator comes last is the decimal mark; drop the other one.
        thousands = "," if text.rfind(",") < text.rfind(".") else "."
        text = text.replace(thousands, "")
    for sep in ".,":
        groups = text.split(sep)
        if len(groups) > 1 and all(len(g) == 3 for g in groups[1:]):
            text = text.replace(sep, "")  # thousands separators
    return float(text.replace(",", "."))


def _parse_amount(value_str: str, suffix: Optional[str]) -> float:
    """Convert a number string with optional k/m/thousand/million suffix to a float."""
    multiplier = {"k": 1_000, "thousand": 1_000, "m": 1_000_000, "million": 1_000_000}
    return _parse_number(value_str) * multiplier.get((suffix or "").lower(), 1)


def analyze_query(query: str) -> Dict[str, Any]:
    """
    Analyze a natural language query and extract structured filters.
    Returns {"filters": {...}, "adas": [...], "semantic_query": "..."}
    """
    filters: Dict[str, Any] = {}
    text = normalize(query)

    # --- Organization detection: first matching keyword wins ---
    for keyword, canonical in _ORGANIZATION_MAP.items():
        if starts_a_word(text, [keyword]):
            filters["organization"] = canonical
            break

    # --- Risk level detection ---
    for level, patterns in _RISK_PATTERNS:
        if any(re.search(p, text) for p in patterns):
            filters["risk_level"] = level
            break
    else:
        if re.search(_RISK_ANY, text):
            filters["risk_level"] = FLAGGED_LEVELS

    # --- Budget detection ---
    range_match = _BUDGET_RANGE.search(text)
    if range_match:
        filters["budget_min"] = _parse_amount(range_match.group(1), range_match.group(2))
        filters["budget_max"] = _parse_amount(range_match.group(3), range_match.group(4))
    else:
        min_match = _BUDGET_MIN.search(text)
        if min_match:
            filters["budget_min"] = _parse_amount(min_match.group(1), min_match.group(2))
        max_match = _BUDGET_MAX.search(text)
        if max_match:
            filters["budget_max"] = _parse_amount(max_match.group(1), max_match.group(2))

    # The full original query goes to the embedding model.
    return {
        "filters": filters,
        "adas": _ADA.findall(query),
        "semantic_query": query,
    }
