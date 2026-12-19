"""Look up what a decision only references: contractors (ΓΕΜΗ), linked decisions, signers."""
from typing import Any, Dict, List

from app.data_ingestion.gemi import add_company_start_dates
from app.data_ingestion.scraper import add_related_dates
from app.data_ingestion.signers import add_signers


def enrich(contracts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return add_signers(add_related_dates(add_company_start_dates(contracts)))
