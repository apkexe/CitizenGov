"""The chat: the model answers from the operations in tools.py."""
import json
import logging
from typing import Any, Dict, List, Tuple

from app.assistant.tools import ContractTools, TOOL_SPECS, coverage
from app.watchdog.agent import chat_completion

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 6

SYSTEM_PROMPT = """You are CitizenGov, an assistant for Greek public procurement data from Diavgeia.

You answer from the contract-award decisions in the database, through the tools. They run exact
queries over all the contracts, so:
- Every number, name, ΑΔΑ and amount in your answer must come from a tool result in this conversation.
  Never estimate or invent one. If the tools return nothing, say so.
- For counts, totals and rankings use find_contracts or summarize, never search_topic (it only gives examples).
- When a list is cut short, give the full count ("matching") and say you show the top ones.
- Cite contracts by their ΑΔΑ.
- Questions that ask for an explanation or advice need no tool: answer them from your knowledge of
  Greek procurement, briefly.

Facts about the data:
- Risk: the risk metrics send a contract to an AI audit when its supplier is in the network's core (N1)
  and its award is anomalous (C4), or when it looks like a project split under the direct-award
  ceiling (A3c: €30,000 net / €37,200 with VAT; €60,000 / €74,400 for works). The audit's verdict is
  High or Medium; every other contract is Low.
- Many awards name no contractor; they cannot be grouped by contractor.
- Some amounts are an identifier typed into the amount field (a ΑΦΜ, a CPV code): those contracts carry
  `amount_warning` and appear in `flagged_amounts`. Give totals without them (`..._without_flagged`)
  and name the flagged contracts.

The database covers these ministries and periods:
{coverage}

Answer in the language of the question (usually Greek). Amounts in euros with Greek separators (€1.234.567)."""


def answer(question: str, tools: ContractTools, history: List[Dict[str, str]] = ()) -> Tuple[str, List[Dict[str, Any]]]:
    """The answer to a question, and the tool calls made for it ({tool, arguments, result})."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(coverage=coverage(tools.df))},
                *history, {"role": "user", "content": question}]
    calls = []
    for _ in range(MAX_TOOL_ROUNDS):
        reply = chat_completion(messages, TOOL_SPECS)
        if not reply.get("tool_calls"):
            return reply["content"], calls
        messages.append({"role": "assistant", "content": reply.get("content"), "tool_calls": reply["tool_calls"]})
        for call in reply["tool_calls"]:
            arguments = json.loads(call["function"]["arguments"])
            result = tools.run(call["function"]["name"], arguments)
            logger.info(f"Tool {call['function']['name']}({arguments})")
            calls.append({"tool": call["function"]["name"], "arguments": arguments, "result": result})
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(result, ensure_ascii=False, default=str)})
    # Out of tool rounds: answer from what was found
    return chat_completion(messages)["content"], calls
