"""Validate the auditor's JSON reply, asking the LLM to correct an invalid one."""
import json
import logging
from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError


logger = logging.getLogger(__name__)

class RiskAssessment(BaseModel):
    contractor: str = Field(..., description="The name of the company awarded the contract")
    category: str = Field(..., description="The category of the contract")
    budget: float = Field(..., description="The total budget in Euros")
    risk_level: Literal["Low", "Medium", "High"] = Field(..., description="The assessed risk level")
    risk_summary: str = Field(..., description="A brief, 1-2 sentence explanation of the risk level")

def parse_llm_response(response_text: str, max_retries: int = 3, original_prompt: str = "") -> Optional[RiskAssessment]:
    """The first JSON object in the reply, validated; max_retries counts the first attempt."""
    current_attempt = 1
    current_text = response_text

    while current_attempt <= max_retries:
        try:
            clean_text = current_text.strip()
            if clean_text.startswith("```json"):
                clean_text = clean_text[7:]
            if clean_text.startswith("```"):
                clean_text = clean_text[3:]
            if clean_text.endswith("```"):
                clean_text = clean_text[:-3]
            clean_text = clean_text.strip()
            
            start = clean_text.find('{')
            end = clean_text.rfind('}')
            if start != -1 and end != -1:
                clean_text = clean_text[start:end+1]

            data = json.loads(clean_text)
            
            validated_data = RiskAssessment(**data)
            return validated_data
            
        except (json.JSONDecodeError, ValidationError) as e:
            logger.warning(f"Attempt {current_attempt} failed to parse LLM output. Error: {e}")
            
            if current_attempt == max_retries:
                logger.error(f"Failed to parse LLM response after {max_retries} attempts.")
                return None
            
            retry_prompt = f"""
{original_prompt}

Your previous response failed validation. 
Error details: {str(e)}

You MUST output ONLY a valid JSON object. Fix the errors and try again.
"""
            logger.info("Retrying LLM call with error feedback...")
            current_text = _fallback_call(retry_prompt)
            current_attempt += 1

    return None

def _fallback_call(prompt: str) -> str:
    """Helper to do the LLM call for a retry (imported here: agent imports this module)."""
    from app.watchdog.agent import call_llm
    from app.prompts.templates import WATCHDOG_SYSTEM_PROMPT
    return call_llm(system_prompt=WATCHDOG_SYSTEM_PROMPT, user_prompt=prompt)
