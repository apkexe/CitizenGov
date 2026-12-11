"""
Module B, Task 2 & 3: AI Auditing and Output Mapping
The Watchdog Agent sends flagged contracts to the configured LLM (Azure OpenAI,
OpenAI or OpenRouter) and maps the results back onto the contracts.
"""
import json
import logging
from typing import List, Dict, Any, Tuple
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


def _build_request(system_prompt: str, user_prompt: str) -> Tuple[str, dict, dict]:
    """Return (url, headers, payload) for the active provider."""
    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    }

    if config.ACTIVE_PROVIDER == "azure":
        # Azure routes by deployment name in the URL and authenticates with an api-key header.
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


def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Send one chat completion request to the active provider and return the reply text."""
    if config.DEMO_MODE:
        logger.info("DEMO MODE: Simulating LLM response.")
        return DEMO_AUDIT_RESPONSE

    url, headers, payload = _build_request(system_prompt, user_prompt)
    response = None
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=config.LLM_TIMEOUT)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except Exception as e:
        logger.error(f"{config.ACTIVE_PROVIDER} API call failed: {e}")
        if response is not None:
            logger.error(f"Response details: {response.text}")
        raise


def audit_contracts(contracts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Passes flagged contracts (Medium risk) to the AI Agent for full auditing.
    Updates the contract objects in-place with the final risk assessment.
    """
    for c in contracts:
        # Only audit contracts that the rule engine flagged, to save API costs
        if c.get("risk_level") != "Medium":
            continue

        user_prompt = build_watchdog_prompt(
            contract_description=c.get("description", ""),
            budget=float(c.get("budget", 0)),
            contractor=c.get("contractor", ""),
            category=c.get("category", "")
        )

        logger.info(f"Auditing contract {c.get('id')} via AI...")
        try:
            raw_response = call_llm(WATCHDOG_SYSTEM_PROMPT, user_prompt)

            # Module C: Fallback parser
            parsed_assessment = parser.parse_llm_response(raw_response, max_retries=3, original_prompt=user_prompt)

            if parsed_assessment:
                # Module B Task 3: Output Mapping
                c["risk_level"] = parsed_assessment.risk_level
                c["risk_summary"] = parsed_assessment.risk_summary
                logger.info(f"AI Audit Complete: Risk Level '{c['risk_level']}' mapped.")
            else:
                logger.warning(f"AI Audit Failed for contract {c.get('id')} – retaining rule-engine defaults.")

        except Exception as e:
            logger.error(f"Agent failed to audit contract {c.get('id')}: {e}")

    return contracts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_contract = [{
        "id": "test1",
        "contractor": "WebDesigners Ltd.",
        "description": "High budget allocated for a basic website update; awarded to a company registered only 3 days prior.",
        "budget": 150000,
        "category": "IT Services",
        "risk_level": "Medium"  # Force audit
    }]
    res = audit_contracts(test_contract)
    print(json.dumps(res, indent=2))
