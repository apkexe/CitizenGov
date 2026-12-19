import pytest

from app import api
from app.data_ingestion.scraper import ORG_ID_TO_LABEL


@pytest.mark.parametrize("issue_date", [1773273600000, "1773273600000"])
def test_payload_accepts_diavgeia_timestamps(issue_date):
    payload = api.DiavgeiaPayload(ada="A", subject="Προμήθεια", issue_date=issue_date)
    assert api.to_contract(payload.model_dump())["date"] == 1773273600000


def test_organization_id_is_mapped_to_a_ministry():
    payload = api.DiavgeiaPayload(ada="A", subject="s", issue_date="2026-02-18", organization_id="6")
    assert api.to_contract(payload.model_dump())["organization"] == ORG_ID_TO_LABEL["6"]


def test_contractor_tax_ids_are_kept():
    payload = api.DiavgeiaPayload(ada="A", subject="s", issue_date=1, contractor_afm="094019245,998158101")
    assert api.to_contract(payload.model_dump())["contractor_afm"] == "094019245,998158101"


def test_organization_label_is_kept_without_an_id():
    payload = api.DiavgeiaPayload(ada="A", subject="s", issue_date="2026-02-18", organization="Δήμος Χ")
    assert api.to_contract(payload.model_dump())["organization"] == "Δήμος Χ"


class FakeStore:
    def __init__(self, stored):
        self.stored = set(stored)
        self.ingested = []

    def existing_ids(self, ids):
        return self.stored & set(ids)

    def list_contracts(self, limit=None):
        return []

    def ingest_contracts(self, contracts):
        self.ingested.extend(contracts)


def test_batch_skips_contracts_already_stored(monkeypatch):
    store = FakeStore(stored={"OLD"})
    audited = []
    monkeypatch.setattr(api, "get_vector_store", lambda: store)
    monkeypatch.setattr(api, "audit_contracts", lambda cs: audited.extend(cs) or cs)

    api.process_and_ingest([
        {"ada": "OLD", "subject": "s", "issue_date": 1},
        {"ada": "NEW", "subject": "s", "issue_date": 1},
    ])

    assert [c["id"] for c in audited] == ["NEW"]
    assert [c["id"] for c in store.ingested] == ["NEW"]


def test_parallel_requests_share_one_vector_store(monkeypatch):
    import threading, time
    created = []

    class SlowStore:
        def __init__(self):
            time.sleep(0.05)
            created.append(self)

    monkeypatch.setattr(api, "VectorStore", SlowStore)
    monkeypatch.setattr(api, "_vector_store", None)
    threads = [threading.Thread(target=api.get_vector_store) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(created) == 1


def test_parallel_posts_of_one_contract_are_audited_once(monkeypatch):
    import threading
    store = FakeStore(stored=set())
    store.ingest_contracts = lambda cs: store.stored.update(c["id"] for c in cs)
    audited = []
    monkeypatch.setattr(api, "get_vector_store", lambda: store)
    monkeypatch.setattr(api, "audit_contracts", lambda cs: audited.extend(cs) or cs)

    payload = [{"ada": "SAME", "subject": "s", "issue_date": 1}]
    threads = [threading.Thread(target=api.process_and_ingest, args=(payload,)) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [c["id"] for c in audited] == ["SAME"]
