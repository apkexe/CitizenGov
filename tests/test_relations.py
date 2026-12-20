import json
from datetime import date

import pytest

from app import relations
from app.data_ingestion import scraper, signers
from app.relations import FATHER_NAME, SAME_NAME, SAME_SURNAME, name_key, name_match

FIRST_NAMES = {name_key(n) for n in ("ΓΕΩΡΓΙΟΣ", "ΗΛΙΑΣ", "ΜΑΡΙΑ")}


@pytest.mark.parametrize("forms", [
    ("ΠΑΠΑΔΟΠΟΥΛΟΣ", "Παπαδόπουλο", "ΠΑΠΑΔΟΠΟΥΛΟΥ"),   # nominative, accusative, female
    ("ΠΑΓΩΝΗΣ", "ΠΑΓΩΝΗ"),
    ("ΖΥΓΟΓΙΑΝΝΗΣ", "ZΥΓΟΓΙΑΝΝΗΣ"),                    # the second starts with a Latin Z
])
def test_name_forms_share_a_key(forms):
    assert len({name_key(f) for f in forms}) == 1


@pytest.mark.parametrize("text, match", [
    ("ΗΛΙΑΣ ΧΡΥΣΙΚΟΣ ΚΑΙ ΣΙΑ ΕΤΕΡΟΡΡΥΘΜΟΣ ΕΤΑΙΡΕΙΑ", SAME_NAME),
    ("ΧΡΥΣΙΚΟΥ,,ΜΑΡΙΑ,ΓΕΩΡΓΙΟΣ", SAME_SURNAME),          # a woman of the same family name
    ("ΠΑΠΑΔΑΚΗΣ ΗΛΙΑΣ ΙΚΕ", ""),
])
def test_name_match(text, match):
    assert name_match("ΧΡΥΣΙΚΟΣ", "ΗΛΙΑΣ", text, FIRST_NAMES) == match


def test_a_surname_made_from_a_first_name_needs_the_first_name_too():
    assert name_match("ΓΕΩΡΓΙΟΥ", "ΗΛΙΑΣ", "ΝΟΜΙΚΟΣ ΓΕΩΡΓΙΟΣ ΑΕ", FIRST_NAMES) == ""
    assert name_match("ΓΕΩΡΓΙΟΥ", "ΗΛΙΑΣ", "ΓΕΩΡΓΙΟΥ ΗΛΙΑΣ ΙΚΕ", FIRST_NAMES) == SAME_NAME


def test_one_word_is_not_both_surname_and_first_name():
    assert name_match("ΓΕΩΡΓΙΟΥ", "ΓΕΩΡΓΙΟΣ", "ΓΕΩΡΓΙΟΥ ΑΕ", FIRST_NAMES) == ""


@pytest.mark.parametrize("person, match", [
    ("ΔΗΜΟΠΟΥΛΟΣ ΔΗΜΗΤΡΙΟΣ ΕΥΑΓΓΕΛΟΣ", SAME_NAME),
    ("ΔΗΜΟΠΟΥΛΟΣ ΕΥΑΓΓΕΛΟΣ ΔΗΜΗΤΡΙΟΣ", FATHER_NAME),       # the person's father bears the official's name
    ("ΔΗΜΟΠΟΥΛΟΥ ΜΑΡΙΑ ΓΕΩΡΓΙΟΣ", SAME_SURNAME),
    ("ΔΗΜΟΠΟΥΛΟΣ ΔΗΜΗΤΡΙΟΣ", SAME_NAME),                   # no father's name given
])
def test_registry_persons_are_surname_first_names_father(person, match):
    assert relations.person_match("ΔΗΜΟΠΟΥΛΟΣ", "ΔΗΜΗΤΡΙΟΣ", person, FIRST_NAMES) == match


def test_contractor_names_split_per_tax_id():
    assert relations.contractors({"contractor_afm": "1,2", "contractor": "Α ΑΕ, Β ΟΕ"}) == [("1", "Α ΑΕ"), ("2", "Β ΟΕ")]
    assert relations.contractors({"contractor_afm": "1,2", "contractor": "ΑΛΦΑ, ΒΗΤΑ, ΓΑΜΑ"}) == [
        ("1", "ΑΛΦΑ, ΒΗΤΑ, ΓΑΜΑ"), ("2", "ΑΛΦΑ, ΒΗΤΑ, ΓΑΜΑ")]
    assert relations.contractors({"contractor_afm": "", "contractor": "Unknown"}) == []


@pytest.mark.parametrize("position, political", [
    ("Αναπληρωτής Υπουργός", True),
    ("Διευθυντής · Γενικός Γραμματέας", True),
    ("Υπηρεσιακός Γραμματέας", False),
    ("Διοικητής", False),
])
def test_political_positions(position, political):
    assert relations.is_political(position) == political


def contract(ada, afm, vendor, signer, budget=1000.0):
    last, first, position = signer
    return {"id": ada, "contractor_afm": afm, "contractor": vendor, "date": 1, "budget": budget,
            "description": "", "organization": "Υπ", "decision_type": "Δ.1", "risk_level": "Low",
            "signers": json.dumps([{"id": last, "last": last, "first": first, "position": position}])}


def test_vendor_signer_pairs():
    minister = ("ΧΡΥΣΙΚΟΣ", "ΗΛΙΑΣ", "Υπουργός")
    director = ("ΑΛΦΑΣ", "ΝΙΚΟΣ", "Διευθυντής")
    awards = relations.signed_awards([
        contract("1", "100", "ΗΛΙΑΣ ΧΡΥΣΙΚΟΣ ΟΕ", minister, 500),
        contract("2", "100", "ΗΛΙΑΣ ΧΡΥΣΙΚΟΣ ΟΕ", minister, 700),
        contract("3", "200", "ΒΗΤΑ ΑΕ", minister),
        contract("4", "100", "ΗΛΙΑΣ ΧΡΥΣΙΚΟΣ ΟΕ", director),
        {**contract("5", "", "Unknown", director), "contractor_afm": ""},   # names no contractor
    ])
    pairs = relations.vendor_signer_pairs(awards).set_index(["signer_id", "afm"])
    pair = pairs.loc[("ΧΡΥΣΙΚΟΣ", "100")]
    assert (pair["awards"], pair["total"], pair["name_match"], pair["political"]) == (2, 1200, SAME_NAME, True)
    assert pair["share_of_signer"] == pytest.approx(2 / 3)
    assert pair["share_of_vendor"] == pytest.approx(2 / 3)
    assert pairs.loc[("ΑΛΦΑΣ", "100"), "name_match"] == ""
    assert len(pairs) == 3


def test_registry_matches_and_sister_companies():
    profiles = {
        "100": {"found": True, "persons": [{"name": "ΧΡΥΣΙΚΟΥ ΜΑΡΙΑ", "role": "Διαχειριστής"},
                                           {"name": "ΒΗΤΑΣ ΚΩΣΤΑΣ", "role": "Εταίρος"}]},
        "200": {"found": True, "persons": [{"name": "Βήτας Κώστας", "role": "Πρόεδρος ΔΣ"}]},
        "300": {"found": False},
    }
    [match] = relations.registry_matches("ΧΡΥΣΙΚΟΣ", "ΗΛΙΑΣ", profiles["100"], FIRST_NAMES)
    assert (match["name"], match["match"]) == ("ΧΡΥΣΙΚΟΥ ΜΑΡΙΑ", SAME_SURNAME)
    assert relations.sister_companies("100", profiles) == {"200": ["Βήτας Κώστας"]}


def test_signer_position_is_the_one_in_the_issuing_unit():
    signer = {"units": [{"uid": "1", "positionLabel": "Διευθυντής"}, {"uid": "2", "positionLabel": "Γενικός Γραμματέας"}]}
    assert signers.signer_position(signer, ["2"]) == "Γενικός Γραμματέας"
    assert signers.signer_position(signer, ["9"]) == "Διευθυντής · Γενικός Γραμματέας"


def test_add_signers(monkeypatch):
    official = {"firstName": "ΗΛΙΑΣ ", "lastName": "ΧΡΥΣΙΚΟΣ", "units": [{"uid": "7", "positionLabel": "Υπουργός"}]}
    monkeypatch.setattr(signers, "fetch_signer", {"S1": official}.get)
    monkeypatch.setattr(signers, "REQUEST_PAUSE", 0)
    legacy = {"id": "B"}   # posted to /api/ingest: no signer ids
    [signed, unsigned] = signers.add_signers([{"id": "A", "signer_ids": "S1", "unit_ids": "7"}, legacy])
    assert json.loads(signed["signers"]) == [{"id": "S1", "last": "ΧΡΥΣΙΚΟΣ", "first": "ΗΛΙΑΣ", "position": "Υπουργός"}]
    assert unsigned == {"id": "B"}


def test_search_runs_in_windows_the_api_accepts(monkeypatch):
    queries = []
    monkeypatch.setattr(scraper, "_get", lambda url, params: queries.append(params["q"]) or {"decisions": []})
    scraper.fetch_pair_decisions("S1", "100", date(2025, 1, 1), date(2025, 12, 31))
    assert queries == [
        'signerUid:"S1" AND receiverAFM:"100" AND issueDate:[DT(2025-07-05T00:00:00) TO DT(2025-12-31T23:59:59)]',
        'signerUid:"S1" AND receiverAFM:"100" AND issueDate:[DT(2025-01-06T00:00:00) TO DT(2025-07-04T23:59:59)]',
        'signerUid:"S1" AND receiverAFM:"100" AND issueDate:[DT(2025-01-01T00:00:00) TO DT(2025-01-05T23:59:59)]',
    ]
