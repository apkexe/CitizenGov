import json

import pytest

from app.assistant import chat
from app.assistant.tools import ContractTools, contracts_frame

DEFENCE, FINANCE = "Υπουργείο Εθνικής Άμυνας", "Υπουργείο Οικονομικών"


def stored(ada, ministry, amount, contractor="ΑΛΦΑ ΑΕ", afm="100", risk="Low", flags="", subject="Προμήθεια καυσίμων",
           decision_type="Δ.1", status="PUBLISHED", signer=("ΧΡΥΣΙΚΟΣ", "ΗΛΙΑΣ", "Υπουργός"), date=1767225600000,
           warning=""):
    last, first, position = signer
    return {"id": ada, "status": status, "date": date, "organization": ministry, "contractor": contractor,
            "contractor_afm": afm, "budget": amount, "risk_level": risk, "risk_flags": flags,
            "decision_type": decision_type, "category": "Supplies", "description": subject,
            "signers": json.dumps([{"id": "S", "last": last, "first": first, "position": position}]),
            "risk_summary": "", "risk_reasons": "", "amount_warning": warning}


@pytest.fixture
def tools():
    contracts = [
        stored("A", DEFENCE, 1000, risk="High", flags="N1, C4"),
        stored("B", DEFENCE, 5000, contractor="ΒΗΤΑ ΟΕ", afm="200", flags="A3c", subject="Καθαρισμός κτιρίων"),
        stored("C", FINANCE, 300, decision_type="Δ.2.2", signer=("ΑΛΦΑΣ", "ΝΙΚΟΣ", "Διευθυντής"), date=1735689600000),
        stored("D", FINANCE, 99, contractor="Unknown", afm=""),
        stored("E", FINANCE, 1e9, status="REVOKED"),
    ]
    return ContractTools(contracts_frame(contracts), semantic_search=lambda query, n: ["E", "B", "A"])


def test_revoked_decisions_are_left_out(tools):
    assert set(tools.df["id"]) == {"A", "B", "C", "D"}


def test_totals_without_flagged_amounts():
    tools = ContractTools(contracts_frame([stored("A", DEFENCE, 1000), stored("B", DEFENCE, 801022970, warning="ΑΦΜ")]),
                          semantic_search=lambda query, n: [])
    result = tools.find_contracts({"ministry": DEFENCE})
    assert (result["total_amount"], result["total_amount_without_flagged"]) == (801023970, 1000)
    assert result["flagged_amounts"] == [{"id": "B", "amount": 801022970, "warning": "ΑΦΜ"}]
    assert tools.summarize("ministry")["top"][0]["amount_without_flagged"] == 1000


def test_find_counts_all_matches_and_lists_the_top(tools):
    result = tools.find_contracts({"ministry": DEFENCE}, limit=1)
    assert (result["matching"], result["total_amount"], result["shown"]) == (2, 6000, 1)
    assert result["contracts"][0]["id"] == "B"


@pytest.mark.parametrize("filters, ids", [
    ({"flag": "C4"}, {"A"}),
    ({"text": "ΚΑΥΣΙΜ"}, {"A", "C", "D"}),            # accents and case ignored
    ({"contractor": "βήτα"}, {"B"}),
    ({"contractor": "200"}, {"B"}),
    ({"political_signer": True}, {"A", "B", "D"}),
    ({"signer": "αλφας"}, {"C"}),
    ({"procedure": "competitive"}, {"C"}),
    ({"no_tender": False}, {"C"}),
    ({"date_to": "2025-12-31"}, {"C"}),
    ({"risk_levels": ["High", "Medium"], "amount_min": 500}, {"A"}),
])
def test_filters(tools, filters, ids):
    assert {c["id"] for c in tools.find_contracts(filters, limit=30)["contracts"]} == ids


def test_summarize_per_contractor_skips_awards_without_one(tools):
    result = tools.summarize("contractor", order_by="amount")
    assert result["matching_contracts"] == 3
    assert result["top"] == [{"group": "ΒΗΤΑ ΟΕ (ΑΦΜ 200)", "count": 1, "amount": 5000, "amount_without_flagged": 5000},
                             {"group": "ΑΛΦΑ ΑΕ (ΑΦΜ 100)", "count": 2, "amount": 1300, "amount_without_flagged": 1300}]


def test_summarize_per_flag(tools):
    assert tools.summarize("flag")["top"] == [{"group": "A3c", "count": 1, "amount": 5000, "amount_without_flagged": 5000},
                                              {"group": "C4", "count": 1, "amount": 1000, "amount_without_flagged": 1000},
                                              {"group": "N1", "count": 1, "amount": 1000, "amount_without_flagged": 1000}]


def test_topic_search_keeps_semantic_order_and_filters(tools):
    assert [c["id"] for c in tools.search_topic("καθαριότητα")["contracts"]] == ["B", "A"]
    assert [c["id"] for c in tools.search_topic("καθαριότητα", {"flag": "N1"})["contracts"]] == ["A"]


def test_get_contracts_reports_unknown_ids(tools):
    result = tools.get_contracts(["A", "ZZZ"])
    assert [c["id"] for c in result["contracts"]] == ["A"] and result["not_found"] == ["ZZZ"]


def test_bad_arguments_go_back_to_the_model(tools):
    assert "unknown filters" in tools.run("find_contracts", {"filters": {"vendor": "x"}})["error"]
    assert "error" in tools.run("summarize", {"group_by": "colour"})
    assert tools.run("drop_table", {}) == {"error": "unknown tool drop_table"}


def test_the_answer_uses_tool_results(tools, monkeypatch):
    replies = iter([
        {"content": None, "tool_calls": [{"id": "1", "type": "function", "function": {
            "name": "find_contracts", "arguments": json.dumps({"filters": {"ministry": DEFENCE}})}}]},
        {"content": "2 συμβάσεις, €6.000."},
    ])
    sent = []
    monkeypatch.setattr(chat, "chat_completion", lambda messages, tools=None: sent.append(list(messages)) or next(replies))
    text, calls = chat.answer("Πόσες συμβάσεις έχει η Άμυνα;", tools)
    assert text == "2 συμβάσεις, €6.000."
    assert calls[0]["result"]["matching"] == 2
    assert json.loads(sent[1][-1]["content"])["matching"] == 2     # the result went back to the model
