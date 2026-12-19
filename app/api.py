import logging
import threading
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
from typing import Optional, List, Union

from app.data_ingestion.embeddings import VectorStore
from app.risk import assess
from app.watchdog.agent import audit_contracts
from app.data_ingestion.enrich import enrich
from app.data_ingestion.scraper import ORG_ID_TO_LABEL, _infer_category, latest_versions, parse_decision

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="CitizenGov Pipeline API")


class DiavgeiaPayload(BaseModel):
    ada: str
    subject: str
    issue_date: Union[int, str]  # Diavgeia sends a millisecond timestamp
    contractor: Optional[str] = "Unknown"
    contractor_afm: Optional[str] = ""  # comma-separated ΑΦΜ
    budget: Optional[float] = 0.0
    organization: Optional[str] = "Unknown"
    organization_id: Optional[str] = None  # Diavgeia organizationId; mapped to a ministry label


_store_lock = threading.Lock()
_pipeline_lock = threading.Lock()
_vector_store = None


def get_vector_store() -> VectorStore:
    """One store and embedding model per process (requests run in parallel threads)."""
    global _vector_store
    with _store_lock:
        if _vector_store is None:
            _vector_store = VectorStore()
        return _vector_store


def to_contract(data: dict) -> dict:
    issue_date = data.get("issue_date")
    if isinstance(issue_date, str) and issue_date.isdigit():
        issue_date = int(issue_date)  # same type as the timestamps already stored
    organization = (
        ORG_ID_TO_LABEL.get(str(data.get("organization_id") or ""))
        or data.get("organization")
        or "Unknown"
    )
    return {
        "id": data.get("ada"),
        "contractor": data.get("contractor") or "Unknown",
        "contractor_afm": data.get("contractor_afm") or "",
        "budget": float(data.get("budget") or 0.0),
        "date": issue_date,
        "description": data.get("subject", ""),
        "organization": organization,
        "category": _infer_category(data.get("subject", "")),
    }


def process_decisions(decisions: List[dict]):
    """Ingest raw Diavgeia award decisions, parsed as the bulk fetcher parses them."""
    with _pipeline_lock:
        _process([parse_decision(d) for d in latest_versions(decisions)])


def process_and_ingest(payloads: List[dict]):
    """Enrich, score, audit and store new contracts as one batch, one batch at a time
    (parallel batches would audit the same contract twice); stored ones are skipped."""
    contracts = [to_contract(p) for p in payloads]
    with _pipeline_lock:
        _process(contracts)


def _process(contracts: List[dict]):
    vs = get_vector_store()
    already_stored = vs.existing_ids([c["id"] for c in contracts])
    contracts = [c for c in contracts if c["id"] not in already_stored]
    if already_stored:
        logger.info(f"Skipping {len(already_stored)} contract(s) already in ChromaDB.")
    if not contracts:
        return
    contracts = enrich(contracts)
    contracts = assess(contracts, history=vs.list_contracts())
    contracts = audit_contracts(contracts)
    vs.ingest_contracts(contracts)
    logger.info(f"Successfully ingested {len(contracts)} contract(s) into ChromaDB.")


@app.get("/api/health")
async def health():
    """Healthcheck endpoint for n8n and monitoring."""
    return {"status": "ok"}


@app.get("/api/contracts")
def list_contracts():
    """List up to 100 contracts stored in ChromaDB."""
    try:
        contracts = get_vector_store().list_contracts(limit=100)
        return {"contracts": contracts, "count": len(contracts)}
    except Exception as e:
        logger.error(f"Failed to list contracts: {e}")
        return {"contracts": [], "count": 0, "error": str(e)}


@app.post("/api/ingest")
async def ingest_webhook(payload: DiavgeiaPayload, background_tasks: BackgroundTasks):
    """
    Receives contract data from n8n webhook and processes it in the background.
    """
    background_tasks.add_task(process_and_ingest, [payload.model_dump()])
    return {"status": "success", "message": f"Contract {payload.ada} queued for processing"}


@app.post("/api/ingest/decisions")
async def ingest_decisions(decisions: List[dict], background_tasks: BackgroundTasks):
    """
    Receives raw Diavgeia award decisions (Δ.1, Δ.2.2) as the search API returns them, as the
    n8n workflow sends them, and processes them together in the background.
    """
    background_tasks.add_task(process_decisions, decisions)
    return {"status": "success", "message": f"{len(decisions)} decisions queued for processing"}


@app.post("/api/ingest/batch")
async def ingest_batch(payloads: List[DiavgeiaPayload], background_tasks: BackgroundTasks):
    """
    Receives multiple contracts at once and processes them together in the background,
    so the rule engine can compare them with each other.
    """
    background_tasks.add_task(process_and_ingest, [p.model_dump() for p in payloads])
    return {"status": "success", "message": f"{len(payloads)} contracts queued for processing"}
