"""
ΓΕΜΗ business registry client, by contractor ΑΦΜ.
Spec: https://opendata-api.businessportal.gr/api-docs. Limit: 8 requests per minute.
"""
import json
import logging
import threading
import time
from datetime import date, datetime, timezone
from functools import lru_cache
from typing import Any, Dict, List, Optional

import requests

from app import config

logger = logging.getLogger(__name__)

REQUESTS_PER_MINUTE = 8
DROP_RETRY_WAITS = (5, 15, 45)   # seconds before each retry of a dropped connection
_request_lock = threading.Lock()
_last_request = 0.0


def _get(path: str, params: Optional[dict] = None) -> requests.Response:
    """GET, spaced to REQUESTS_PER_MINUTE across threads; rate limits and dropped connections are retried."""
    global _last_request
    drops = 0
    while True:
        with _request_lock:
            time.sleep(max(0.0, _last_request + 60 / REQUESTS_PER_MINUTE - time.monotonic()))
            _last_request = time.monotonic()
            try:
                response = requests.get(f"{config.GEMI_BASE_URL}{path}", params=params,
                                        headers={"api_key": config.GEMI_API_KEY}, timeout=30)
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
                if drops == len(DROP_RETRY_WAITS):
                    raise
                logger.warning(f"ΓΕΜΗ connection dropped ({e}); retrying in {DROP_RETRY_WAITS[drops]}s")
                time.sleep(DROP_RETRY_WAITS[drops])
                drops += 1
                continue
        if response.status_code != 429:
            return response
        wait = int(response.headers.get("Retry-After", 60))
        logger.info(f"ΓΕΜΗ rate limit reached, retrying in {wait}s")
        time.sleep(wait)


@lru_cache(maxsize=None)
def active_statuses() -> frozenset:
    response = _get("/metadata/companyStatuses")
    response.raise_for_status()
    return frozenset(str(s["id"]) for s in response.json() if s["isActive"])   # ids are strings here, numbers in a company


@lru_cache(maxsize=None)
def find_company(afm: str) -> Optional[Dict[str, Any]]:
    """The head-office record for this ΑΦΜ, or None if not registered."""
    if not (afm.isdigit() and len(afm) <= 9):    # foreign tax ids and placeholders are not in ΓΕΜΗ
        return None
    response = _get("/companies", {"afm": afm.zfill(9)})  # the API wants 9 digits
    if response.status_code == 404:
        return None
    response.raise_for_status()
    companies = response.json()["searchResults"]
    if not companies:
        return None
    return next((c for c in companies if not c["isBranch"]), companies[0])


def company_profile(afm: str) -> Dict[str, Any]:
    """The fields CitizenGov stores; {"found": False} when not registered."""
    company = find_company(afm)
    if company is None:
        return {"found": False}
    persons = [{
        "name": (p["personName"] or p["businessName"]).strip(),   # a person, or a company as partner
        "role": p["role"],
        "from": p["dtFrom"] or "",
        "to": p["dtTo"] or "",
        "percentage": p["percentage"] or "",
    } for p in company["persons"]]
    address = " ".join(str(company[k]) for k in ("street", "streetNumber", "zipCode", "city") if company[k])
    return {
        "found": True,
        "start": company["incorporationDate"] or "",   # null for some companies
        "active": str(company["status"]["id"]) in active_statuses(),
        "status": company["status"]["descr"],
        "status_change": company["lastStatusChange"] or "",
        "legal_type": company["legalType"]["descr"],
        "capital": sum(c["capitalStock"] for c in company["capital"]),
        "persons": persons,
        "address": address.upper(),
    }


def contract_afms(contract: Dict[str, Any]) -> List[str]:
    return [a.strip() for a in (contract.get("contractor_afm") or "").split(",") if a.strip()]


def apply_profiles(contract: Dict[str, Any], profiles: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Store the contractors' profiles and the youngest one's founding date (the risk signal)."""
    afms = contract_afms(contract)
    contract["company_profiles"] = json.dumps({a: profiles[a] for a in afms}, ensure_ascii=False)
    starts = [profiles[a]["start"] for a in afms if profiles[a]["found"] and profiles[a]["start"]]
    if starts:
        contract["company_start_date"] = max(starts)
    return contract


def add_company_start_dates(contracts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Look the contractors up and store their profiles; a no-op without GEMI_API_KEY."""
    if not config.GEMI_API_KEY:
        return contracts
    afms = sorted({a for c in contracts for a in contract_afms(c)})
    profiles = {a: company_profile(a) for a in afms}
    for c in contracts:
        if contract_afms(c):
            apply_profiles(c, profiles)
    logger.info(f"ΓΕΜΗ: {sum(p['found'] for p in profiles.values())} of {len(afms)} contractors are registered companies.")
    return contracts


def company_age_days(company_start: str, contract_date) -> Optional[int]:
    """Days from founding to the contract (a millisecond timestamp, as int or digits, or an ISO date)."""
    if isinstance(contract_date, str) and contract_date.isdigit():
        contract_date = int(contract_date)
    if isinstance(contract_date, int):
        decided = datetime.fromtimestamp(contract_date / 1000, tz=timezone.utc).date()
    elif contract_date:
        decided = date.fromisoformat(str(contract_date)[:10])
    else:
        return None
    return (decided - date.fromisoformat(company_start)).days
