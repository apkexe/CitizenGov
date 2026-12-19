"""The AI auditor's few-shot prompt, and date formatting."""
from datetime import datetime, timezone

from app.data_ingestion.gemi import company_age_days

WATCHDOG_SYSTEM_PROMPT = """
You are CitizenGov Watchdog, an expert AI auditor specializing in public sector procurement.
Your objective is to analyze public contracts to detect potential fraud, waste, or financial anomalies.

CRITICAL INSTRUCTION: You must output ONLY perfectly formatted JSON.
Do not include any conversational text, markdown formatting blocks (like ```json), or explanations outside the JSON object.

Extract and analyze the contract details, and return a single JSON object with EXACTLY these keys:
- "contractor" (string): the name of the company awarded the contract
- "category" (string): the category of the contract
- "budget" (number): the total budget in Euros
- "risk_level" (string): MUST be exactly "Low", "Medium", or "High"
- "risk_summary" (string): A brief, 1-2 sentence explanation of why this risk level was assigned. Look for red flags like short company registration times, unusual budgets for basic tasks, or vague descriptions.

Below are 3 flawless examples of input text and the exact expected JSON output.

Example 1:
Input: "Contract awarded to TechCorp for server maintenance, €45,000. TechCorp has been a vendor for 10 years."
Output: {"contractor": "TechCorp", "category": "IT Services", "budget": 45000, "risk_level": "Low", "risk_summary": "Standard budget for IT maintenance with an established vendor."}

Example 2:
Input: "Consulting services regarding public park layouts awarded to newly-formed 'GreenSpace LLC' for €850,000."
Output: {"contractor": "GreenSpace LLC", "category": "Consulting", "budget": 850000, "risk_level": "High", "risk_summary": "Extremely high budget allocated for standard consulting, awarded to a company with no prior trading history."}

Example 3:
Input: "Procurement of 500 office chairs from OfficeSupplies Inc. for €75,000."
Output: {"contractor": "OfficeSupplies Inc.", "category": "Equipment", "budget": 75000, "risk_level": "Medium", "risk_summary": "The unit price per chair (€150) is slightly above the market average, warranting a mild review."}
"""

def build_watchdog_prompt(contract_description: str, budget: float, contractor: str, category: str,
                          company_start_date: str = "", contract_date=None, red_flags: str = "") -> str:
    """Builds the explicit prompt for auditing a contract."""
    founded = ""
    if company_start_date:
        age = company_age_days(company_start_date, contract_date)
        when = f", {age} days before this contract" if age is not None else ""
        founded = f" The contractor was founded on {company_start_date}{when} (Greek business registry ΓΕΜΗ)."
    flags = f"\nRed flags raised by CitizenGov's metrics (evidence, not verdicts): {red_flags}" if red_flags else ""
    return f"""
Analyze the following public procurement contract.

Input: "Contract awarded to {contractor} for {contract_description}, €{budget}. Category: {category}.{founded}"{flags}
Output:"""

def format_date(date_value) -> str:
    """Convert various date formats to human-readable string."""
    if not date_value:
        return ""
    # n8n sends the Diavgeia timestamp as a string of digits
    if isinstance(date_value, str) and date_value.isdigit():
        date_value = int(date_value)
    if isinstance(date_value, (int, float)) and date_value > 1_000_000_000:
        try:
            ts = date_value / 1000 if date_value > 1_000_000_000_000 else date_value
            return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        except (ValueError, OSError):
            return str(date_value)
    return str(date_value)
