import pytest

from app.data_ingestion.scraper import ORG_ID_TO_LABEL, _infer_category, parse_decision
from app.prompts.templates import format_date


@pytest.mark.parametrize("description, category", [
    ("ΠΡΟΜΗΘΕΙΑ ΚΑΥΣΙΜΩΝ", "Supplies"),
    ("Προμήθεια καυσίμων", "Supplies"),
    ("ΣΥΝΤΗΡΗΣΗ ΕΓΚΑΤΑΣΤΑΣΕΩΝ", "Maintenance"),
    ("ΠΑΡΟΧΗ ΥΠΗΡΕΣΙΩΝ ΚΑΘΑΡΙΟΤΗΤΑΣ", "Maintenance"),
    ("Cleaning of the facility", "Maintenance"),
    ("Road works with asphalt", "Construction"),
    ("Κατακύρωση διαγωνισμού", "Public Expenditure"),  # διαγωνισμός (tender) is not αγώνες (games)
    ("ΑΠΟΦΑΣΗ ΑΝΑΘΕΣΗΣ", "Public Expenditure"),
    ("Ανάπτυξη πληροφοριακού συστήματος", "IT Services"),
])
def test_infer_category(description, category):
    assert _infer_category(description) == category




def test_parse_decision_maps_organization_and_joins_contractors():
    decision = {   # shaped like a Diavgeia search result (Δ.1)
        "ada": "ΑΔΑ-1", "decisionTypeId": "Δ.1", "subject": "Προμήθεια\nκαυσίμων", "issueDate": 1773273600000,
        "publishTimestamp": 1773300000000, "organizationId": "15", "unitIds": ["87659"], "signerIds": ["100092955"],
        "correctedVersionId": None, "status": "PUBLISHED",
        "extraFieldValues": {"awardAmount": {"amount": 1200, "currency": "EUR"}, "cpv": ["09134100-8"],
                             "assignmentType": "Προμήθειες", "relatedDecisions": None,
                             "person": [{"name": "A", "afm": "094019245"}, {"name": "B", "afm": "998158101"}]},
    }
    assert parse_decision(decision) == {
        "id": "ΑΔΑ-1",
        "decision_type": "Δ.1",
        "contractor": "A, B",
        "contractor_afm": "094019245,998158101",
        "budget": 1200.0,
        "currency": "EUR",
        "date": 1773273600000,
        "description": "Προμήθεια καυσίμων",
        "organization": ORG_ID_TO_LABEL["15"],
        "category": "Supplies",
        "cpv": "09134100-8", "assignment_type": "Προμήθειες", "unit_ids": "87659", "signer_ids": "100092955",
        "publish_date": 1773300000000, "adam": "", "related_adas": "", "corrected": False, "status": "PUBLISHED",
    }


@pytest.mark.parametrize("value, expected", [
    (1773273600000, "2026-03-12"),
    ("1773273600000", "2026-03-12"),
    ("2026-02-18", "2026-02-18"),
    ("", ""),
])
def test_format_date(value, expected):
    assert format_date(value) == expected




def raw_decision(**extra_fields):
    """A Diavgeia search result (Δ.1), with extraFieldValues overridden by `extra_fields`."""
    extra = {"awardAmount": {"amount": 500, "currency": "EUR"}, "cpv": None, "assignmentType": "Υπηρεσίες",
             "relatedDecisions": None, "person": []}
    return {"ada": "ΑΔΑ-2", "decisionTypeId": "Δ.1", "subject": "Ανάθεση", "issueDate": 1, "publishTimestamp": 2,
            "organizationId": "6", "unitIds": ["1"], "signerIds": ["2"], "correctedVersionId": None,
            "status": "PUBLISHED", "extraFieldValues": {**extra, **extra_fields}}


@pytest.mark.parametrize("person", [None, [], {"afm": "", "name": "", "afmCountry": "EL", "afmType": "EL"}])
def test_decision_without_a_contractor(person):
    contract = parse_decision(raw_decision(person=person))
    assert (contract["contractor"], contract["contractor_afm"]) == ("Unknown", "")


def test_missing_amount_and_linked_adas_with_spaces():
    contract = parse_decision(raw_decision(awardAmount=None, relatedDecisions=[{"relatedDecisionsADA": "ΑΒΓ-1 "}]))
    assert (contract["budget"], contract["currency"], contract["related_adas"]) == (0.0, "EUR", "ΑΒΓ-1")


def test_linked_payment_and_commitment_dates(monkeypatch):
    from app.data_ingestion import scraper
    linked = {"PAY-1": {"decisionTypeId": "Β.2.2", "issueDate": 300}, "PAY-2": {"decisionTypeId": "Β.2.2", "issueDate": 200},
              "COM-1": {"decisionTypeId": "Β.1.3", "issueDate": 100}, "GONE": None}
    monkeypatch.setattr(scraper, "fetch_decision", linked.get)
    [contract] = scraper.add_related_dates([{"id": "A", "related_adas": "PAY-1,PAY-2,COM-1,GONE"}])
    assert (contract["related_payment_date"], contract["related_commitment_date"]) == (200, 100)


def test_only_the_latest_version_of_a_decision_is_kept():
    from app.data_ingestion.scraper import latest_versions
    original, corrected = raw_decision(), {**raw_decision(), "publishTimestamp": 99, "subject": "Διόρθωση"}
    assert latest_versions([corrected, original]) == [corrected]
