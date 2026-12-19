"""LLM client (Azure OpenAI, OpenAI or OpenRouter) and the AI audit of escalated contracts."""
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple
import requests

from app import config
from app.prompts.templates import build_watchdog_prompt, WATCHDOG_SYSTEM_PROMPT
import app.prompts.parser as parser

logger = logging.getLogger(__name__)

DEMO_AUDIT_RESPONSE = """{
  "contractor": "Simulated Contractor",
  "category": "IT Services",
  "budget": 999999,
  "risk_level": "High",
  "risk_summary": "Simulated AI Audit: High budget allocated for a basic website update; awarded to a company registered only 3 days prior."
}"""


DROP_RETRY_WAITS = (5, 15, 45)   # seconds before each retry of a dropped connection


def _build_request(messages: List[Dict[str, Any]], tools: Optional[List[dict]]) -> Tuple[str, dict, dict]:
    """Return (url, headers, payload) for the active provider."""
    payload: Dict[str, Any] = {"messages": messages}
    if tools:
        payload["tools"] = tools

    if config.ACTIVE_PROVIDER == "azure":
        # GPT-5.x deployments accept only the default temperature, so none is sent.
        url = (
            f"{config.AZURE_OPENAI_ENDPOINT.rstrip('/')}/openai/deployments/"
            f"{config.AZURE_OPENAI_DEPLOYMENT}/chat/completions"
            f"?api-version={config.AZURE_OPENAI_API_VERSION}"
        )
        headers = {"api-key": config.AZURE_OPENAI_API_KEY, "Content-Type": "application/json"}
        return url, headers, payload

    if config.ACTIVE_PROVIDER == "openai":
        url = f"{config.OPENAI_BASE_URL}/chat/completions"
        api_key, model = config.OPENAI_API_KEY, config.OPENAI_MODEL
    else:
        url = f"{config.OPENROUTER_BASE_URL}/chat/completions"
        api_key, model = config.OPENROUTER_API_KEY, config.LLM_MODEL

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload["model"] = model
    payload["temperature"] = config.LLM_TEMPERATURE
    return url, headers, payload


def chat_completion(messages: List[Dict[str, Any]], tools: Optional[List[dict]] = None) -> Dict[str, Any]:
    """One chat completion; the reply message, with `tool_calls` when the model calls tools."""
    url, headers, payload = _build_request(messages, tools)
    drops = 0
    while True:
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=config.LLM_TIMEOUT)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
            if drops == len(DROP_RETRY_WAITS):
                raise
            logger.warning(f"{config.ACTIVE_PROVIDER} connection dropped ({e}); retrying in {DROP_RETRY_WAITS[drops]}s")
            time.sleep(DROP_RETRY_WAITS[drops])
            drops += 1
            continue
        if response.status_code != 429:
            break
        wait = int(response.headers.get("Retry-After", 10))
        logger.info(f"{config.ACTIVE_PROVIDER} rate limit reached, retrying in {wait}s")
        time.sleep(wait)
    if not response.ok:
        raise RuntimeError(f"{config.ACTIVE_PROVIDER} returned HTTP {response.status_code}: {response.text}")
    return response.json()["choices"][0]["message"]


def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Send one system + user prompt and return the reply text."""
    if config.DEMO_MODE:
        logger.info("DEMO MODE: Simulating LLM response.")
        return DEMO_AUDIT_RESPONSE
    return chat_completion([{"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}])["content"]


def audit_contract(c: Dict[str, Any]) -> Dict[str, Any]:
    """Ask the LLM to audit one contract and map its assessment onto the contract."""
    user_prompt = build_watchdog_prompt(
        contract_description=c.get("description", ""),
        budget=float(c.get("budget", 0)),
        contractor=c.get("contractor", ""),
        category=c.get("category", ""),
        company_start_date=c.get("company_start_date", ""),
        contract_date=c.get("date"),
        red_flags=c.get("risk_reasons", ""),
    )
    assessment = parser.parse_llm_response(call_llm(WATCHDOG_SYSTEM_PROMPT, user_prompt), max_retries=3, original_prompt=user_prompt)
    if assessment:
        c["risk_level"] = assessment.risk_level
        c["risk_summary"] = assessment.risk_summary
        logger.info(f"AI Audit Complete: Risk Level '{c['risk_level']}' mapped.")
    else:
        logger.warning(f"AI audit of {c.get('id')} gave no valid assessment; keeping the risk metrics' result.")
    return c


def audit_contracts(contracts: List[Dict[str, Any]], workers: int = 8) -> List[Dict[str, Any]]:
    """Audit the escalated contracts (risk_level "Medium") in place, several at a time."""
    escalated = [c for c in contracts if c.get("risk_level") == "Medium"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(audit_contract, escalated))
    return contracts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_contract = [{
        "id": "test1",
        "contractor": "WebDesigners Ltd.",
        "description": "High budget allocated for a basic website update; awarded to a company registered only 3 days prior.",
        "budget": 150000,
        "category": "IT Services",
        "risk_level": "Medium"
    }]
    res = audit_contracts(test_contract)
    print(json.dumps(res, indent=2))
