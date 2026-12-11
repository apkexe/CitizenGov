import pytest

from app.rag.query_analyzer import analyze_query, _parse_number

DEFENCE = "Υπουργείο Εθνικής Άμυνας"


def filters(query):
    return analyze_query(query)["filters"]


@pytest.mark.parametrize("query, level", [
    ("Ποιες συμβάσεις έχουν χαμηλό κίνδυνο;", "Low"),
    ("Συμβάσεις χαμηλού ρίσκου", "Low"),
    ("Συμβάσεις χαμηλής επικινδυνότητας", "Low"),
    ("Συμβάσεις μεσαίου κινδύνου", "Medium"),
    ("Συμβάσεις υψηλού κινδύνου", "High"),
    ("Ποιες συμβάσεις έχουν υψηλό ρίσκο;", "High"),
    ("Βρες ύποπτες συμβάσεις", "High"),
    ("show me high risk contracts", "High"),
    ("show me medium risk contracts", "Medium"),
])
def test_risk_level(query, level):
    assert filters(query)["risk_level"] == level


@pytest.mark.parametrize("query", [
    "Ποιες συμβάσεις του Υπουργείου Εθνικής Άμυνας παρουσιάζουν κίνδυνο;",
    "Defence contracts with any risk",
])
def test_risk_without_a_level_means_flagged(query):
    assert filters(query) == {"organization": DEFENCE, "risk_level": ["High", "Medium"]}


@pytest.mark.parametrize("query", ["αγορά ασφάλτου", "cleaning contracts"])
def test_words_that_only_look_like_risk_levels(query):
    assert "risk_level" not in filters(query)


def test_strategy_is_not_defence():
    assert filters("στρατηγική επικοινωνίας").get("organization") != DEFENCE


@pytest.mark.parametrize("query", ["στρατιωτικές εγκαταστάσεις", "Υπουργείο Εθνικής Άμυνας", "ΑΜΥΝΑ"])
def test_defence(query):
    assert filters(query)["organization"] == DEFENCE


@pytest.mark.parametrize("text, value", [
    ("1.250.000", 1_250_000),
    ("1,250,000", 1_250_000),
    ("1.250.000,50", 1_250_000.5),
    ("1,250,000.50", 1_250_000.5),
    ("100.000", 100_000),
    ("1.5", 1.5),
    ("1,5", 1.5),
    ("100.", 100),
])
def test_parse_number(text, value):
    assert _parse_number(text) == value


@pytest.mark.parametrize("query, expected", [
    ("contracts over 1.250.000", {"budget_min": 1_250_000}),
    ("contracts over 100.000 euro", {"budget_min": 100_000}),
    ("contracts above €1.5m", {"budget_min": 1_500_000}),
    ("contracts under 50k", {"budget_max": 50_000}),
    ("between 50k and 200k", {"budget_min": 50_000, "budget_max": 200_000}),
    ("over 2 million", {"budget_min": 2_000_000}),
    ("over 50 more items", {"budget_min": 50}),
])
def test_budget(query, expected):
    assert filters(query) == expected


@pytest.mark.parametrize("query, adas", [
    ("Τι ρίσκο έχει η σύμβαση ΨΩΟΛ46ΜΤΛΒ-3Ψ0;", ["ΨΩΟΛ46ΜΤΛΒ-3Ψ0"]),
    ("Σύγκρινε 9ΚΔΥΗ-ΟΝ4 και 92ΝΓ6-ΙΚΑ", ["9ΚΔΥΗ-ΟΝ4", "92ΝΓ6-ΙΚΑ"]),
    ("Συμβάσεις υψηλού κινδύνου", []),
])
def test_ada_detection(query, adas):
    assert analyze_query(query)["adas"] == adas
