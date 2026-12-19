"""Accent- and case-insensitive text matching."""
import re
import unicodedata
from typing import Iterable


def normalize(text: str) -> str:
    """Lowercase without accents: 'ΠΡΟΜΗΘΕΙΑ' == 'Προμήθεια' == 'προμηθεια'."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def starts_a_word(text: str, stems: Iterable[str]) -> bool:
    """True if a stem starts a word, so 'αγορ' does not match 'κατηγορια'."""
    return any(re.search(r"\b" + re.escape(normalize(stem)), text) for stem in stems)
