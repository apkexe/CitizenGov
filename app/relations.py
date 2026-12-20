"""
Vendors and the officials who sign their awards: award pairs, and the official's name in the
vendor's name or ΓΕΜΗ persons. A name match is a lead to check, never a finding.
"""
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

from app.data_ingestion.scraper import AWARD_TYPES, DECISION_PAGE, decision_type_labels
from app.data_ingestion.signers import POLITICAL_POSITIONS
from app.text_utils import normalize

SAME_NAME = "Ίδιο ονοματεπώνυμο"
SAME_SURNAME = "Ίδιο επώνυμο"
FATHER_NAME = "Ίδιο επώνυμο, πατρώνυμο το όνομα του υπογράφοντος"

# Latin letters typed for their Greek look-alikes
_LOOKALIKES = str.maketrans("abehikmnoptxyz", "αβεηικμνορτχυζ")


def words(text: str) -> List[str]:
    """Words of three letters or more (drops initials and 'ΑΕ', 'ΟΕ')."""
    return re.findall(r"[^\W\d_]{3,}", normalize(text))


def name_key(word: str) -> str:
    """One key for the forms of a Greek name: ΠΑΠΑΔΟΠΟΥΛΟΣ, Παπαδόπουλο, ΠΑΠΑΔΟΠΟΥΛΟΥ."""
    word = normalize(word)
    if re.search("[α-ω]", word):
        word = word.translate(_LOOKALIKES)
    word = word.removesuffix("ς").removesuffix("σ")
    return word[:-2] + "ο" if word.endswith("ου") else word


def name_match(last: str, first: str, text: str, first_name_keys: Set[str]) -> str:
    """SAME_NAME, SAME_SURNAME or "". A surname that is also a first name (ΓΕΩΡΓΙΟΥ) needs the first name too."""
    keys = [name_key(w) for w in words(text)]
    surname = [k for k in map(name_key, words(last)) if k in keys]
    if not surname:
        return ""
    rest = list(keys)
    for k in surname:
        rest.remove(k)
    if any(name_key(w) in rest for w in words(first)):
        return SAME_NAME
    return SAME_SURNAME if any(k not in first_name_keys for k in surname) else ""


def contractors(contract: Dict[str, Any]) -> List[Tuple[str, str]]:
    """(ΑΦΜ, name) per contractor; names that do not split one per ΑΦΜ stay whole."""
    afms = [a for a in contract["contractor_afm"].split(",") if a]
    names = contract["contractor"].split(", ")
    return list(zip(afms, names)) if len(names) == len(afms) else [(a, contract["contractor"]) for a in afms]


def is_political(position: str) -> bool:
    return any(p in POLITICAL_POSITIONS for p in position.split(" · "))


def signed_awards(contracts: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    """One row per award, contractor and signer. A joint award counts in full for each contractor."""
    rows = [{
        "signer_id": s["id"], "signer": f"{s['last']} {s['first']}", "last": s["last"], "first": s["first"],
        "position": s["position"], "afm": afm, "vendor": vendor,
        "id": c["id"], "date": int(c["date"]), "budget": float(c["budget"]), "description": c["description"],
        "organization": c["organization"], "decision_type": c["decision_type"], "risk_level": c["risk_level"],
    } for c in contracts if c.get("signers") for afm, vendor in contractors(c) for s in json.loads(c["signers"])]
    return pd.DataFrame(rows)


def vendor_signer_pairs(awards: pd.DataFrame) -> pd.DataFrame:
    """Per official and vendor: awards, total, dates, the share of each side's awards, and the name match."""
    pairs = awards.groupby(["signer_id", "afm"]).agg(
        signer=("signer", "first"), last=("last", "first"), first=("first", "first"),
        position=("position", "first"), organization=("organization", "first"),
        vendor=("vendor", "first"), awards=("id", "nunique"), total=("budget", "sum"),
        since=("date", "min"), until=("date", "max"),
    ).reset_index()
    signer_awards = awards.groupby("signer_id")["id"].nunique()
    vendor_awards = awards.groupby("afm")["id"].nunique()
    pairs["share_of_signer"] = pairs["awards"] / pairs["signer_id"].map(signer_awards)
    pairs["share_of_vendor"] = pairs["awards"] / pairs["afm"].map(vendor_awards)
    first_names = first_name_keys(awards)
    pairs["name_match"] = [name_match(p.last, p.first, p.vendor, first_names) for p in pairs.itertuples()]
    pairs["political"] = pairs["position"].map(is_political)
    return pairs.sort_values("total", ascending=False, ignore_index=True)


def first_name_keys(awards: pd.DataFrame) -> Set[str]:
    """Keys of the officials' first names, from which many surnames are made."""
    return {name_key(w) for first in awards["first"].unique() for w in words(first)}


PAYMENT_TYPES = ("Β.2.1", "Β.2.2")   # expense approval, payment finalisation


def decision_amount(decision: Dict[str, Any], afm: str) -> Optional[float]:
    """The amount an award or payment decision gives this recipient; None for other types."""
    extra = decision["extraFieldValues"]
    if decision["decisionTypeId"] in AWARD_TYPES:
        return (extra["awardAmount"] or {}).get("amount")
    if decision["decisionTypeId"] in PAYMENT_TYPES:
        return sum(s["expenseAmount"]["amount"] for s in extra["sponsor"] if s["sponsorAFMName"]["afm"].strip() == afm)
    return None


def pair_decisions(decisions: List[Dict[str, Any]], afm: str) -> pd.DataFrame:
    """One pair's decisions, newest first, with Diavgeia links."""
    labels = decision_type_labels()
    return pd.DataFrame([{
        "id": d["ada"], "date": d["issueDate"], "type": labels[d["decisionTypeId"]],
        "subject": d["subject"], "amount": decision_amount(d, afm), "link": DECISION_PAGE.format(ada=d["ada"]),
    } for d in decisions], columns=["id", "date", "type", "subject", "amount", "link"])


def company_profiles(contracts: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Stored ΓΕΜΗ profiles by ΑΦΜ."""
    profiles: Dict[str, Dict[str, Any]] = {}
    for c in contracts:
        if c.get("company_profiles"):
            profiles.update(json.loads(c["company_profiles"]))
    return profiles


def person_match(last: str, first: str, person: str, first_name_keys: Set[str]) -> str:
    """name_match for a ΓΕΜΗ person, written SURNAME FIRST(S) FATHER: a first name found only in the
    father's name (the last of three or more words) is FATHER_NAME, a possible parent and child."""
    match = name_match(last, first, person, first_name_keys)
    words_ = person.split()
    if match == SAME_NAME and len(words_) >= 3 and name_match(last, first, " ".join(words_[:-1]), first_name_keys) != SAME_NAME:
        return FATHER_NAME
    return match


def registry_matches(last: str, first: str, profile: Dict[str, Any], first_name_keys: Set[str]) -> List[Dict[str, Any]]:
    """The vendor's ΓΕΜΗ owners and board members whose name matches the official's."""
    return [{**person, "match": match} for person in profile.get("persons", [])
            if (match := person_match(last, first, person["name"], first_name_keys))]


def registry_match(last: str, first: str, profile: Dict[str, Any], first_name_keys: Set[str]) -> str:
    """The strongest match between the official and any one of the vendor's ΓΕΜΗ persons."""
    found = {m["match"] for m in registry_matches(last, first, profile, first_name_keys)}
    return next((m for m in (SAME_NAME, FATHER_NAME, SAME_SURNAME) if m in found), "")


def sister_companies(afm: str, profiles: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
    """Other contractors sharing a ΓΕΜΗ person with this one: {ΑΦΜ: shared names}."""
    people = {normalize(p["name"]) for p in profiles[afm].get("persons", [])}
    shared = {other: sorted({p["name"] for p in profile.get("persons", []) if normalize(p["name"]) in people})
              for other, profile in profiles.items() if other != afm}
    return {other: names for other, names in shared.items() if names}
