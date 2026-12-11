import logging
import threading
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
from typing import Optional, List, Union

from app.data_ingestion.embeddings import VectorStore
from app.watchdog.rules import evaluate_rules
from app.watchdog.agent import audit_contracts
from app.data_ingestion.scraper import ORG_ID_TO_LABEL, _infer_category

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="CitizenGov Pipeline API")


class DiavgeiaPayload(BaseModel):
    ada: str
    subject: str
    issue_date: Union[int, str]  # Diavgeia sends a millisecond timestamp
    contractor: Optional[str] = "Unknown"
    budget: Optional[float] = 0.0
    organization: Optional[str] = "Unknown"
    organization_id: Optional[str] = None  # Diavgeia organizationId; mapped to a ministry label


_store_lock = threading.Lock()
_pipeline_lock = threading.Lock()
_vector_store = None


def get_vector_store() -> VectorStore:
    """One store (and one embedding model) for the whole process. Requests run in
    parallel threads; without the lock each would load its own model."""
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
        "budget": float(data.get("budget") or 0.0),
        "date": issue_date,
        "description": data.get("subject", ""),
        "organization": organization,
        "category": _infer_category(data.get("subject", "")),
    }


def process_and_ingest(payloads: List[dict]):
    """Run rules -> AI audit -> ChromaDB on new contracts, as one batch.
    Contracts already stored are skipped, so a polling n8n flow does not pay for re-audits.
    Batches are processed one at a time: n8n posts contracts in bursts, and parallel runs
    would both compete for the embedding model and audit the same new contract twice."""
    contracts = [to_contract(p) for p in payloads]
    with _pipeline_lock:
        _process(contracts)


def _process(contracts: List[dict]):
    try:
        vs = get_vector_store()
        already_stored = vs.existing_ids([c["id"] for c in contracts])
        contracts = [c for c in contracts if c["id"] not in already_stored]
        if already_stored:
            logger.info(f"Skipping {len(already_stored)} contract(s) already in ChromaDB.")
        if not contracts:
            return

        contracts = evaluate_rules(contracts)
        contracts = audit_contracts(contracts)
        vs.ingest_contracts(contracts)
        logger.info(f"Successfully ingested {len(contracts)} contract(s) into ChromaDB.")
    except Exception as e:
        logger.error(f"Failed to ingest contracts {[c['id'] for c in contracts]}: {e}")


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


@app.post("/api/ingest/batch")
async def ingest_batch(payloads: List[DiavgeiaPayload], background_tasks: BackgroundTasks):
    """
    Receives multiple contracts at once and processes them together in the background,
    so the rule engine can compare them with each other.
    """
    background_tasks.add_task(process_and_ingest, [p.model_dump() for p in payloads])
    return {"status": "success", "message": f"{len(payloads)} contracts queued for processing"}
