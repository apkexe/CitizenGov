import pytest

from app.data_ingestion.scraper import CATEGORIES, ORG_ID_TO_LABEL, _infer_category, parse_decision
from app.prompts.templates import format_date
from app.watchdog.rules import BASELINE_AVERAGES, evaluate_rules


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


def test_every_category_has_a_baseline():
    assert set(BASELINE_AVERAGES) == set(CATEGORIES)


@pytest.mark.parametrize("category", CATEGORIES)
def test_single_contract_can_be_flagged_in_every_category(category):
    contract = {"id": "x", "category": category, "budget": BASELINE_AVERAGES[category] * 10 + 10_001}
    assert evaluate_rules([contract])[0]["risk_level"] == "Medium"


def test_parse_decision_maps_organization_and_joins_contractors():
    decision = {
        "ada": "ΑΔΑ-1",
        "subject": "Προμήθεια\nκαυσίμων",
        "issueDate": 1773273600000,
        "organizationId": "15",
        "extraFieldValues": {"awardAmount": {"amount": 1200}, "person": [{"name": "A"}, {"name": "B"}]},
    }
    assert parse_decision(decision) == {
        "id": "ΑΔΑ-1",
        "contractor": "A, B",
        "budget": 1200.0,
        "date": 1773273600000,
        "description": "Προμήθεια καυσίμων",
        "organization": ORG_ID_TO_LABEL["15"],
        "category": "Supplies",
    }


@pytest.mark.parametrize("value, expected", [
    (1773273600000, "2026-03-12"),
    ("1773273600000", "2026-03-12"),
    ("2026-02-18", "2026-02-18"),
    ("", ""),
])
def test_format_date(value, expected):
    assert format_date(value) == expected


def contract(i, category, budget):
    return {"id": str(i), "category": category, "budget": budget}


def test_outlier_is_compared_with_its_peers_not_itself():
    # 5x its peers: flagged. Including itself in the average (old behaviour) hid it.
    batch = [contract(i, "Supplies", 5_000) for i in range(4)] + [contract(9, "Supplies", 25_000)]
    assert [c["risk_level"] for c in evaluate_rules(batch)] == ["Low"] * 4 + ["Medium"]


def test_contract_alone_in_its_category_uses_the_baseline():
    batch = [contract(i, "Supplies", 1_000) for i in range(6)] + [contract(9, "Budget Commitments", 15_800_000)]
    result = evaluate_rules(batch)
    assert result[-1]["risk_level"] == "Medium"
    assert "historical Budget Commitments average" in result[-1]["risk_summary"]


def test_context_table_carries_the_audit_reason():
    from app.prompts.templates import format_contracts_as_context
    table = format_contracts_as_context([{
        "id": "A", "contractor": "X | Y", "budget": 1000, "risk_level": "High",
        "risk_summary": "Unknown contractor.", "organization": "O", "date": 1773273600000, "description": "d",
    }])
    assert table.splitlines()[2] == "| A | X / Y | €1,000 | High | Unknown contractor. | O | 2026-03-12 | d |"
