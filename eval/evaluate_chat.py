"""
Score the chat's answers to eval/questions.csv against the references (1-5), with the LLM as judge.

Usage:
    python eval/evaluate_chat.py [--output eval/results.csv]
"""
import argparse
import csv
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import DEMO_MODE
from app.data_ingestion.embeddings import VectorStore
from app.watchdog.agent import call_llm
from app.assistant import chat
from app.assistant.tools import ContractTools, contracts_frame

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("chat_evaluator")

EVAL_SYSTEM_PROMPT = """You are an impartial evaluator comparing an AI assistant's answer against a reference answer.

Score the AI answer from 1 to 5:
- 5: Perfect — all key facts match the reference, numbers are correct or very close, no hallucinations.
- 4: Good — main facts are correct, minor omissions or rounding differences.
- 3: Acceptable — partially correct, some key facts present but missing important details.
- 2: Poor — mostly wrong or very incomplete, but shows some relevant knowledge.
- 1: Fail — completely wrong, irrelevant, or hallucinated.

RULES:
- Focus on factual accuracy, not writing style.
- If the AI answer says "I don't have enough data" but the reference has a clear answer, score 2 max.
- Small rounding differences in numbers (e.g., €1.33B vs €1.34B) are acceptable for score 5.
- The AI answer does NOT need to match the reference word-for-word.

Output ONLY a JSON object with exactly these keys:
{"score": <1-5>, "reasoning": "<one sentence explaining the score>"}
"""


def chat_engine(vs: VectorStore):
    """The chat assistant over every stored contract."""
    tools = ContractTools(contracts_frame(vs.list_contracts()),
                          semantic_search=lambda query, n: [c["id"] for c in vs.search_contracts(query, n)])
    return lambda question: chat.answer(question, tools)[0]


def score_answer(question: str, expected: str, actual: str) -> dict:
    """Use the LLM to score the actual answer against the expected one."""
    user_prompt = (
        f"Question: {question}\n\n"
        f"Reference Answer: {expected}\n\n"
        f"AI Answer: {actual}\n\n"
        f"Score the AI answer (1-5):"
    )
    raw = call_llm(EVAL_SYSTEM_PROMPT, user_prompt)
    result = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    return {"score": int(result["score"]), "reasoning": result["reasoning"]}


def main():
    parser = argparse.ArgumentParser(description="CitizenGov chat evaluator")
    parser.add_argument("--input", default=os.path.join(os.path.dirname(__file__), "questions.csv"))
    parser.add_argument("--output", default=os.path.join(os.path.dirname(__file__), "results.csv"))
    args = parser.parse_args()

    if DEMO_MODE:
        sys.exit("No LLM credentials in .env (demo mode): answers and scores would be simulated. Aborting.")

    with open(args.input, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        questions = list(reader)

    logger.info(f"Loaded {len(questions)} questions from {args.input}")

    # results already in the output file are kept, so an interrupted run continues
    fields = ["question", "expected_answer", "actual_answer", "score", "reasoning"]
    results = []
    if os.path.exists(args.output):
        with open(args.output, encoding="utf-8") as f:
            results = [{**r, "score": int(r["score"])} for r in csv.DictReader(f)]
    else:
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()
    done = {r["question"] for r in results}
    logger.info(f"{len(done)} questions already scored in {args.output}")

    vs = VectorStore()
    ask = chat_engine(vs)

    for i, row in enumerate(questions):
        question = row["question"]
        if question in done:
            continue
        expected = row["expected_answer"]
        logger.info(f"[{i+1}/{len(questions)}] {question[:80]}...")

        actual = ask(question)
        logger.info(f"  Answer: {actual[:120]}...")

        eval_result = score_answer(question, expected, actual)
        logger.info(f"  Score: {eval_result['score']}/5 — {eval_result['reasoning']}")

        result = {"question": question, "expected_answer": expected, "actual_answer": actual, **eval_result}
        results.append(result)
        with open(args.output, "a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(result)

        time.sleep(1)

    # Summary (score 0 = the answer or its scoring failed; reported separately)
    scores = [r["score"] for r in results if r["score"] > 0]
    failed = len(results) - len(scores)
    avg = sum(scores) / len(scores) if scores else 0
    dist = {s: scores.count(s) for s in range(1, 6)}

    logger.info("=" * 60)
    logger.info(f"EVALUATION COMPLETE — {len(results)} questions")
    logger.info(f"Average Score: {avg:.2f}/5")
    logger.info(f"Distribution: {dist}")
    logger.info(f"Failed (excluded from the average): {failed}")
    logger.info(f"Results saved to {args.output}")
    logger.info("=" * 60)

    print(f"\nAverage Score: {avg:.2f}/5")
    print(f"Distribution: 5={dist.get(5,0)} | 4={dist.get(4,0)} | 3={dist.get(3,0)} | 2={dist.get(2,0)} | 1={dist.get(1,0)}")
    print(f"Failed (excluded from the average): {failed}")


if __name__ == "__main__":
    main()
