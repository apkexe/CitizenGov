import pytest

from app import config
from app.data_ingestion import gemi
from app.prompts.templates import build_watchdog_prompt


class FakeResponse:
    def __init__(self, status_code, body=None, headers=None):
        self.status_code = status_code
        self.body = body
        self.headers = headers or {}

    def json(self):
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def company(afm, founded, is_branch=False):
    """A search result shaped like the ΓΕΜΗ API's Company schema."""
    return {"arGemi": 123, "afm": afm, "coNameEl": "ΕΤΑΙΡΕΙΑ", "isBranch": is_branch, "incorporationDate": founded,
            "status": {"id": 1, "descr": "Ενεργή"}, "lastStatusChange": None,
            "legalType": {"id": 5, "descr": "Ανώνυμη Εταιρεία"}, "capital": [{"capitalStock": 25000.0, "currency": "EUR"}],
            "persons": [{"personName": "ΠΑΠΑΔΟΠΟΥΛΟΣ ΓΙΑΝΝΗΣ", "businessName": None, "role": "Πρόεδρος", "dtFrom": founded,
                         "dtTo": None, "percentage": None}],
            "street": "ΣΤΑΔΙΟΥ", "streetNumber": "1", "zipCode": "10564", "city": "ΑΘΗΝΑ"}


STATUSES = [{"id": "1", "descr": "Ενεργή", "isActive": True}, {"id": "3", "descr": "Λυθείσα", "isActive": False}]


@pytest.fixture(autouse=True)
def no_throttle(monkeypatch):
    monkeypatch.setattr(gemi, "REQUESTS_PER_MINUTE", 10**9)
    gemi.find_company.cache_clear()
    gemi.active_statuses.cache_clear()
    yield
    gemi.find_company.cache_clear()
    gemi.active_statuses.cache_clear()


@pytest.fixture
def registry(monkeypatch):
    """Answer ΓΕΜΗ searches from a dict ΑΦΜ -> list of companies; record every company search."""
    monkeypatch.setattr(config, "GEMI_API_KEY", "test-key")
    companies, calls = {}, []

    def fake_get(url, params, headers, timeout):
        if url.endswith("/metadata/companyStatuses"):
            return FakeResponse(200, STATUSES)
        calls.append((url, params, headers))
        found = companies.get(params["afm"])
        if found is None:
            return FakeResponse(404)
        return FakeResponse(200, {"searchMetadata": {"totalCount": len(found)}, "searchResults": found})

    monkeypatch.setattr(gemi.requests, "get", fake_get)
    return companies, calls


def test_lookup_by_tax_id_with_the_api_key(registry):
    companies, calls = registry
    companies["094019245"] = [company("094019245", "2015-03-12")]
    assert gemi.company_profile("94019245")["start"] == "2015-03-12"  # padded to 9 digits
    [(url, params, headers)] = calls
    assert url == "https://opendata-api.businessportal.gr/api/opendata/v1/companies"
    assert params == {"afm": "094019245"}
    assert headers == {"api_key": "test-key"}


def test_head_office_wins_over_branch(registry):
    companies, _ = registry
    companies["111111111"] = [company("111111111", "2024-01-01", is_branch=True), company("111111111", "2001-05-05")]
    assert gemi.company_profile("111111111")["start"] == "2001-05-05"


def test_unregistered_tax_id(registry):
    companies, _ = registry
    companies["666666666"] = []                                   # the API answers 200 with no results
    assert gemi.company_profile("222222222") == {"found": False}  # the API answers 404
    assert gemi.company_profile("666666666") == {"found": False}


@pytest.mark.parametrize("afm", ["91-1992535", "10001018J", "-", "0000000000"])
def test_foreign_tax_ids_are_not_looked_up(registry, afm):
    _, calls = registry
    assert gemi.company_profile(afm) == {"found": False}
    assert calls == []


def test_company_profile(registry):
    companies, _ = registry
    companies["333333333"] = [company("333333333", "2011-02-03")]
    assert gemi.company_profile("333333333") == {
        "found": True, "start": "2011-02-03", "active": True, "status": "Ενεργή", "status_change": "",
        "legal_type": "Ανώνυμη Εταιρεία", "capital": 25000.0,
        "persons": [{"name": "ΠΑΠΑΔΟΠΟΥΛΟΣ ΓΙΑΝΝΗΣ", "role": "Πρόεδρος", "from": "2011-02-03", "to": "", "percentage": ""}],
        "address": "ΣΤΑΔΙΟΥ 1 10564 ΑΘΗΝΑ"}
    assert gemi.company_profile("444444444") == {"found": False}


def test_each_tax_id_is_looked_up_once(registry):
    companies, calls = registry
    companies["444444444"] = [company("444444444", "2020-01-01")]
    gemi.company_profile("444444444")
    gemi.company_profile("444444444")
    assert len(calls) == 1


def test_rate_limit_is_retried(monkeypatch):
    monkeypatch.setattr(config, "GEMI_API_KEY", "test-key")
    responses = [FakeResponse(429, headers={"Retry-After": "1"}),
                 FakeResponse(200, {"searchResults": [company("555555555", "2019-09-09")]})]
    waits = []
    monkeypatch.setattr(gemi.requests, "get", lambda *a, **kw: responses.pop(0))
    monkeypatch.setattr(gemi.time, "sleep", lambda s: s > 0.01 and waits.append(s))
    assert gemi.find_company("555555555")["incorporationDate"] == "2019-09-09"
    assert waits == [1]


def test_a_dropped_connection_is_retried(monkeypatch):
    monkeypatch.setattr(config, "GEMI_API_KEY", "test-key")
    outcomes = [gemi.requests.ConnectTimeout("timed out"), gemi.requests.exceptions.ChunkedEncodingError("reset mid-body"),
                FakeResponse(200, {"searchResults": [company("777777777", "2010-10-10")]})]
    waits = []
    monkeypatch.setattr(gemi.time, "sleep", lambda s: s > 0.01 and waits.append(s))

    def get(*args, **kwargs):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    monkeypatch.setattr(gemi.requests, "get", get)
    assert gemi.find_company("777777777")["incorporationDate"] == "2010-10-10"
    assert waits == [5, 15]


def test_requests_keep_to_eight_a_minute(monkeypatch):
    monkeypatch.setattr(gemi, "REQUESTS_PER_MINUTE", 8)
    monkeypatch.setattr(gemi, "_last_request", 0.0)
    clock = iter([1000.0, 1000.0, 1001.0, 1001.0])          # 1 s passes between the two requests
    monkeypatch.setattr(gemi.time, "monotonic", lambda: next(clock))
    waits = []
    monkeypatch.setattr(gemi.time, "sleep", waits.append)
    monkeypatch.setattr(gemi.requests, "get", lambda *a, **kw: FakeResponse(404))
    gemi._get("/companies")
    gemi._get("/companies")
    assert waits == [0.0, 6.5]                                # 60/8 = 7.5 s apart


def test_contract_gets_the_youngest_contractors_start_date(registry):
    companies, _ = registry
    companies["600000001"] = [company("600000001", "1999-01-01")]
    companies["600000002"] = [company("600000002", "2025-11-01")]
    companies["600000003"] = [company("600000003", None)]
    contracts = [
        {"id": "A", "contractor_afm": "600000001,600000002"},
        {"id": "B", "contractor_afm": ""},
        {"id": "C", "contractor_afm": "699999999"},  # a natural person: not in ΓΕΜΗ
        {"id": "D", "contractor_afm": "600000003"},  # registered without a founding date
    ]
    gemi.add_company_start_dates(contracts)
    assert [c.get("company_start_date") for c in contracts] == ["2025-11-01", None, None, None]


def test_no_lookups_without_an_api_key(monkeypatch):
    monkeypatch.setattr(config, "GEMI_API_KEY", "")
    monkeypatch.setattr(gemi.requests, "get", lambda *a, **kw: pytest.fail("no request expected"))
    contracts = [{"id": "A", "contractor_afm": "600000001"}]
    assert gemi.add_company_start_dates(contracts) == [{"id": "A", "contractor_afm": "600000001"}]


@pytest.mark.parametrize("contract_date", [1773273600000, "1773273600000", "2026-03-12"])
def test_company_age_at_the_contract(contract_date):
    assert gemi.company_age_days("2026-03-09", contract_date) == 3


def test_audit_prompt_mentions_a_young_contractor():
    prompt = build_watchdog_prompt("website", 450000, "NEW IKE", "IT Services",
                                   company_start_date="2026-03-09", contract_date=1773273600000)
    assert "founded on 2026-03-09, 3 days before this contract" in prompt


def test_audit_prompt_without_registry_data():
    assert "founded" not in build_watchdog_prompt("website", 450000, "X", "IT Services")
