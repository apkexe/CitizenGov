"""
Text helpers shared by the category rules, the query analyzer and the re-ranker.
"""
import re
import unicodedata
from typing import Iterable


def normalize(text: str) -> str:
    """Lowercase and strip accents (Greek tonos/dialytika), so that
    'ΠΡΟΜΗΘΕΙΑ', 'Προμήθεια' and 'προμηθεια' all compare equal."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def starts_a_word(text: str, stems: Iterable[str]) -> bool:
    """True if any stem appears at the start of a word in the normalized text.

    Matching at word starts keeps 'αγορ' (purchase) from matching 'κατηγορια'
    and 'αγων' (games) from matching 'διαγωνισμος' (tender)."""
    return any(re.search(r"\b" + re.escape(normalize(stem)), text) for stem in stems)
