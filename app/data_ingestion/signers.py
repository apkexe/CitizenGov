"""The officials who signed each decision, with their position in the issuing unit."""
import json
import logging
import time
from functools import lru_cache
from typing import Any, Dict, List

from app.data_ingestion.scraper import REQUEST_PAUSE, _get

logger = logging.getLogger(__name__)

SIGNER_URL = "https://diavgeia.gov.gr/opendata/signers/{uid}.json"

POLITICAL_POSITIONS = ["Υπουργός", "Αναπληρωτής Υπουργός", "Υφυπουργός", "Γενικός Γραμματέας", "Ειδικός Γραμματέας"]


@lru_cache(maxsize=None)
def fetch_signer(uid: str) -> Dict[str, Any]:
    return _get(SIGNER_URL.format(uid=uid))


def signer_position(signer: Dict[str, Any], unit_ids: List[str]) -> str:
    """The official's position in the issuing unit; all their positions when they hold none there."""
    units = [u for u in signer["units"] if u["uid"] in unit_ids] or signer["units"]
    return " · ".join(dict.fromkeys(u["positionLabel"] for u in units if u["positionLabel"]))


def signer_record(uid: str, unit_ids: List[str]) -> Dict[str, str]:
    signer = fetch_signer(uid)
    return {"id": uid, "last": signer["lastName"].strip(), "first": signer["firstName"].strip(),
            "position": signer_position(signer, unit_ids)}


def add_signers(contracts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Store each contract's signers as JSON (`signers`); legacy /api/ingest contracts have none."""
    signed = [c for c in contracts if c.get("signer_ids")]
    uids = sorted({uid for c in signed for uid in c["signer_ids"].split(",")})
    for uid in uids:
        fetch_signer(uid)
        time.sleep(REQUEST_PAUSE)
    for c in signed:
        unit_ids = c["unit_ids"].split(",")
        c["signers"] = json.dumps([signer_record(uid, unit_ids) for uid in c["signer_ids"].split(",")],
                                  ensure_ascii=False)
    logger.info(f"Signers: {len(uids)} officials for {len(contracts)} contracts.")
    return contracts
