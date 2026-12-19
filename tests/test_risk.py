import json

import numpy as np
import pytest

from app.risk.features import build_frame, ceilings, classify_procedure, valid_afm
from app.risk.metrics import METRICS, score_contracts

DAY = 86_400_000
T0 = 1_767_225_600_000  # 2026-01-01


def contract(id, amount, afm="094019245", day=0, unit="U1", cpv="30190000-7", subject="Προμήθεια χαρτιού εκτύπωσης",
             atype="Προμήθειες", **extra):
    return {"id": id, "budget": amount, "contractor_afm": afm, "contractor": "ΕΤΑΙΡΕΙΑ ΑΕ" if afm else "Unknown",
            "date": T0 + day * DAY, "unit_ids": unit, "cpv": cpv, "description": subject, "assignment_type": atype,
            "organization": "Υπουργείο", "signer_ids": "S1", **extra}


def scores(contracts, ids):
    df = build_frame(contracts)
    return df, score_contracts(df, ids)


@pytest.mark.parametrize("subject, procedure", [
    ("Απόφαση απευθείας ανάθεσης για την προμήθεια", "direct"),
    ("ΑΠΟΦΑΣΗ ΑΠ' ΕΥΘΕΙΑΣ ΑΝΑΘΕΣΗΣ", "direct"),
    ("Κατακύρωση με τη διαδικασία της απευθείας ανάθεσης", "direct"),
    ("Προσφυγή σε διαδικασία διαπραγμάτευσης χωρίς δημοσίευση", "negotiated"),
    ("Κατακύρωση αποτελεσμάτων ανοικτού ηλεκτρονικού διαγωνισμού", "competitive"),
    ("Ανάθεση 5ης εκτελεστικής σύμβασης της συμφωνίας-πλαίσιο", "framework"),
    ("ΑΠΟΦΑΣΗ ΑΝΑΘΕΣΗΣ", "unknown"),
])
def test_procedure_from_subject(subject, procedure):
    assert classify_procedure(subject) == procedure


@pytest.mark.parametrize("afm, valid", [("094019245", True), ("998158101", True), ("094019246", False), ("000000000", False), ("12345", False)])
def test_afm_check_digit(afm, valid):
    assert valid_afm(afm) == valid


def test_ceilings_net_and_gross():
    assert ceilings("Προμήθειες") == {"net": 30_000.0, "gross": 37_200.0}
    assert ceilings("Έργα") == {"net": 60_000.0, "gross": 74_400.0}


def test_revoked_decisions_are_left_out():
    df = build_frame([contract("A", 100), contract("B", 100, status="REVOKED")])
    assert df["id"].tolist() == ["A"]


@pytest.mark.parametrize("amount, expected", [(37_200, 1.0), (36_500, 1.0), (30_000, 1.0), (34_000, 0.5), (20_000, 0.0), (40_000, 0.0)])
def test_a2_near_the_net_or_gross_ceiling(amount, expected):
    _, s = scores([contract("A", amount)], ["A2"])
    assert s.at[0, "A2"] == expected


def test_a3_split_project_and_a3c_split_at_the_ceiling():
    split = [contract(f"S{i}", 37_000, day=10 * i) for i in range(3)]             # 3 × just-below-ceiling pieces
    small = [contract("X1", 20_000, afm="998158101", day=0), contract("X2", 19_000, afm="998158101", day=20)]  # split, not at the ceiling
    unrelated = [contract("Y1", 30_000, afm="070408729", day=0),
                 contract("Y2", 30_000, afm="070408729", day=200)]               # same supplier, 200 days apart
    df, s = scores(split + small + unrelated, ["A3", "A3c"])
    a3 = dict(zip(df["id"], s["A3"]))
    a3c = dict(zip(df["id"], s["A3c"]))
    assert [a3[k] for k in ["S0", "S1", "S2", "X1", "X2", "Y1", "Y2"]] == [1, 1, 1, 1, 1, 0, 0]
    assert [a3c[k] for k in ["S0", "S1", "S2", "X1", "X2"]] == [1, 1, 1, 0, 0]


def test_a3_needs_the_same_object():
    pieces = [contract("A", 25_000, cpv="30190000-7"), contract("B", 25_000, cpv="45000000-7", day=5)]
    _, s = scores(pieces, ["A3"])
    assert s["A3"].tolist() == [0, 0]


def test_p5_third_direct_award_within_a_year():
    awards = [contract(f"D{i}", 5_000, day=100 * i, subject="Απόφαση απευθείας ανάθεσης") for i in range(4)]
    _, s = scores(awards, ["P5"])
    assert s["P5"].tolist() == [0, 0, 1, 1]


def test_p6_second_works_direct_award_breaks_the_rule():
    works = [contract(f"W{i}", 50_000, day=200 * i, atype="Έργα", cpv="45000000-7") for i in range(2)]
    _, s = scores(works, ["P6"])
    assert s["P6"].tolist() == [0, 1]


def test_b1_dominant_supplier():
    awards = [contract("A", 90_000), contract("B", 5_000, afm="998158101"), contract("C", 5_000, afm="070408729")]
    _, s = scores(awards, ["B1"])
    assert s["B1"].tolist() == [1, 0, 0]


def test_g1_large_award_without_contractor():
    _, s = scores([contract("A", 100_000, afm=""), contract("B", 1_000, afm="")], ["G1"])
    assert s["G1"].tolist() == [1, 0]


def test_composite_and_themes():
    split = [contract(f"S{i}", 37_000, day=10 * i) for i in range(3)]
    _, s = scores(split, ["A2", "A3", "P5", "G1"])
    assert s["themes"].tolist() == [1, 1, 2]       # A only, then A + P (third award)
    assert s.at[2, "flags"] == "A2, A3, P5"
    assert "A3:" in s.at[2, "reasons"]


def test_registry_metrics_are_not_applicable_without_profiles():
    df, s = scores([contract("A", 1_000)], ["S1", "S5", "N4"])
    assert s[["S1", "S5", "N4"]].isna().all(axis=None)


def profiles(**by_afm):
    return json.dumps(by_afm, ensure_ascii=False)


def test_registry_metrics_with_profiles():
    young = {"found": True, "start": "2025-12-20", "active": True, "status_change": "", "legal_type": "Ιδιωτική Κεφαλαιουχική Εταιρεία",
             "capital": 1, "persons": [{"name": "ΠΑΠΑΔΟΠΟΥΛΟΣ ΓΙΑΝΝΗΣ", "role": "Διαχειριστής", "from": "2025-12-20", "to": "", "percentage": None}],
             "address": "ΣΤΑΔΙΟΥ 1 10564 ΑΘΗΝΑ"}
    sibling = {**young, "start": "2010-01-01", "legal_type": "Ανώνυμη Εταιρεία", "capital": 100_000}
    dissolved = {**sibling, "active": False, "status_change": "2025-06-01", "persons": [], "address": "ΑΛΛΗ 2"}
    awards = [
        contract("YOUNG", 30_000, afm="094019245", company_profiles=profiles(**{"094019245": young})),
        contract("SIB", 30_000, afm="998158101", day=3, company_profiles=profiles(**{"998158101": sibling})),
        contract("DEAD", 10_000, afm="070408729", day=6, company_profiles=profiles(**{"070408729": dissolved})),
        contract("MISSING", 10_000, afm="092202972", day=9, company_profiles=profiles(**{"092202972": {"found": False}})),
    ]
    df, s = scores(awards, ["S1", "S5", "S6", "S8", "S10", "N4", "N5"])
    got = s.assign(id=df["id"]).set_index("id")
    assert got.at["YOUNG", "S1"] == 1 and got.at["SIB", "S1"] == 0
    assert got.at["DEAD", "S5"] == 1
    assert got.at["MISSING", "S6"] == 1                     # "ΕΤΑΙΡΕΙΑ ΑΕ" but not in ΓΕΜΗ
    assert got.at["YOUNG", "S8"] == 1                       # ΙΚΕ with no ownership share disclosed
    assert got.at["YOUNG", "S10"] == 1                      # director appointed 12 days before
    assert got.at["YOUNG", "N4"] == 1 and got.at["SIB", "N4"] == 1   # shared person and address
    assert got.at["YOUNG", "N5"] == 1                       # same-object pieces to linked firms exceed €37,200


def test_every_metric_runs_on_a_small_corpus():
    awards = [contract(f"C{i}", 1_000 * (i + 1), afm=["094019245", "998158101", ""][i % 3], day=7 * i) for i in range(120)]
    df = build_frame(awards)
    s = score_contracts(df)
    assert set(METRICS) <= set(s.columns)
    assert s["composite"].between(0, 1).all()
    assert not np.isinf(s.select_dtypes("number")).any(axis=None)


def test_escalation_tracks():
    import pandas as pd
    from app.risk import escalated
    scores = pd.DataFrame({"N1": [0.5, 0.0, 0.0, 0.5], "C4": [1, 1, 0, 0], "A3c": [0, 0, 1, 0]})
    # core supplier + isolation anomaly, anomaly alone, splitting alone, core alone
    assert escalated(scores).tolist() == [True, False, True, False]


def test_assess_marks_a_split_project_for_audit():
    from app.risk import assess
    history = [contract(f"H{i}", 1_000 * (i + 1), afm=["998158101", "070408729"][i % 2], day=i) for i in range(30)]
    split = [contract(f"S{i}", 37_000, day=40 + 10 * i) for i in range(3)]
    assess(split, history=history)
    assert [c["risk_level"] for c in split] == ["Medium"] * 3
    assert all("A3c" in c["risk_flags"] for c in split)
    assert "just below the ceiling" in split[0]["risk_reasons"]


def test_t6_payment_before_the_award_was_published():
    published = T0 + 5 * DAY
    awards = [contract("EARLY", 1_000, publish_date=published, related_payment_date=T0 + 2 * DAY),
              contract("LATER", 1_000, publish_date=published, related_payment_date=T0 + 9 * DAY),
              contract("NONE", 1_000, publish_date=published)]
    _, s = scores(awards, ["T6"])
    assert s["T6"].tolist() == [1, 0, 0]


def test_tender_awards_are_competitive_and_not_split_pieces():
    tenders = [contract(f"K{i}", 37_000, day=10 * i, decision_type="Δ.2.2") for i in range(3)]
    df, s = scores(tenders, ["A3", "A3c"])
    assert (df["procedure"] == "competitive").all()
    assert s[["A3", "A3c"]].sum().sum() == 0


def test_amounts_that_are_identifiers_are_flagged():
    from app.risk import amount_warnings
    df = build_frame([
        {"id": "A", "budget": 801022970, "contractor_afm": "801022970", "date": 1},       # the supplier's ΑΦΜ
        {"id": "B", "budget": 94029552, "contractor_afm": "", "date": 1},                # another contractor's ΑΦΜ (094029552)
        {"id": "C", "budget": 90911200, "cpv": "90911200-8", "contractor_afm": "094029552", "date": 1},  # its CPV code
        {"id": "D", "budget": 37200, "cpv": "90911200-8", "contractor_afm": "999999999", "date": 1},
    ])
    assert [bool(w) for w in amount_warnings(df)] == [True, True, True, False]
