"""
Precision of the risk metrics on Greek data (no fraud labels): an LLM judge rates samples of each
metric's flags against a random baseline. A proxy, not ground truth.

Usage:
    python eval/evaluate_metrics_greek.py <decisions.jsonl> <output_dir> [--per-metric 25]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import DEMO_MODE
from app.data_ingestion.scraper import _infer_category, parse_decision
from app.risk.features import build_frame
from app.risk.metrics import METRICS, score_contracts
from app.watchdog.agent import call_llm

JUDGE_PROMPT = """You review Greek public procurement data for a transparency watchdog.
You get one contract award from Diavgeia, the other awards by the same buyer to the same supplier,
and (optionally) a red flag that an automatic metric raised, with its definition.
Answer ONLY with JSON: {"pattern_present": true|false|null, "auditor_interest": 1-5, "why": "<one sentence>"}
- pattern_present: true if the evidence shown really supports the flagged condition, false if it is
  an artifact (for example different objects grouped as one, or an ordinary pattern for this buyer).
  null when no flag is given.
- auditor_interest: 1 = routine, nothing to examine; 3 = worth a look; 5 = a procurement auditor
  should clearly examine this contract for favouritism, splitting or waste."""

PROCEDURE_PROMPT = """Read the subject of a Greek public procurement decision and say which award
procedure it states. Answer ONLY with JSON: {"procedure": "direct"|"negotiated"|"framework"|"competitive"|"unknown"}
direct = απευθείας ανάθεση; negotiated = διαπραγμάτευση (with or without publication);
framework = call-off under a framework agreement (εκτελεστική σύμβαση); competitive = open or
concise tender, κατακύρωση of a tender, auction; unknown = the subject does not say."""


def contract_card(row: pd.Series) -> str:
    return (f"ADA {row['id']} | {row['issue']:%Y-%m-%d} | {row['organization']} unit {row['unit']} | "
            f"contractor {row['contractor'] or 'none listed'} | €{row['amount']:,.0f} | CPV {row['cpv'] or '-'} | "
            f"{row['atype']} | subject: {row['subject'][:220]}")


def evidence(df: pd.DataFrame, i: int) -> str:
    row = df.loc[i]
    lines = [contract_card(row)]
    if row["afm"]:
        same = df[(df["unit"] == row["unit"]) & (df["afm"] == row["afm"]) & (df.index != i)].sort_values("issue")
        lines.append(f"Other awards by this buyer to this supplier ({len(same)}):")
        lines += ["  " + contract_card(r) for _, r in same.head(12).iterrows()]
    return "\n".join(lines)


def ask(system: str, user: str) -> dict:
    raw = call_llm(system, user)
    return json.loads(raw[raw.find("{"): raw.rfind("}") + 1])


def judge(df: pd.DataFrame, i: int, metric_id: str = "", reason: str = "") -> dict:
    flag = f"Red flag {metric_id} – {METRICS[metric_id].title}: {reason}" if metric_id else "No red flag given."
    return ask(JUDGE_PROMPT, f"{flag}\n\n{evidence(df, i)}")


def blind_pass(df: pd.DataFrame, output_dir: str, pool: ThreadPoolExecutor, sample_size: int):
    """Re-judge auditor interest with no flag shown, for the metrics' samples and the old rule's flags."""
    from old_rule import evaluate_rules
    judged = pd.read_csv(os.path.join(output_dir, "metric_judgements.csv"))
    index_of = dict(zip(df["id"], df.index))
    ids = sorted(set(judged["id"]) & set(index_of))
    old = pd.DataFrame(evaluate_rules([{"id": i, "budget": a, "category": _infer_category(s)}
                                       for i, a, s in zip(df["id"], df["amount"], df["subject"])]))
    old_flagged = old.loc[old["risk_level"] == "Medium", "id"]
    old_sample = old_flagged.sample(min(sample_size, len(old_flagged)), random_state=3).tolist()
    todo = sorted(set(ids) | set(old_sample))
    verdicts = list(pool.map(lambda a: judge(df, index_of[a]), todo))
    blind = pd.DataFrame([{"id": a, **v} for a, v in zip(todo, verdicts)])
    blind["old_rule_sample"] = blind["id"].isin(old_sample)
    blind.to_csv(os.path.join(output_dir, "blind_judgements.csv"), index=False)
    print(f"blind: {len(blind)} judgements; old rule flags {len(old_flagged)} of {len(df)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("decisions")
    parser.add_argument("output_dir")
    parser.add_argument("--per-metric", type=int, default=25)
    parser.add_argument("--baseline", type=int, default=150)
    parser.add_argument("--procedure-sample", type=int, default=200)
    parser.add_argument("--blind", action="store_true", help="only re-judge sampled contracts with no flag shown")
    args = parser.parse_args()
    if DEMO_MODE:
        sys.exit("No LLM credentials configured: the judge would be simulated. Aborting.")
    os.makedirs(args.output_dir, exist_ok=True)

    df = build_frame([parse_decision(json.loads(line)) for line in open(args.decisions, encoding="utf-8")])
    scores = score_contracts(df)
    pool = ThreadPoolExecutor(max_workers=8)
    if args.blind:
        return blind_pass(df, args.output_dir, pool, args.per_metric * 2)

    # P1: procedure classifier against LLM-read labels
    sample = df.sample(min(args.procedure_sample, len(df)), random_state=0)
    labels = list(pool.map(lambda s: ask(PROCEDURE_PROMPT, s).get("procedure", "unknown"), sample["subject"]))
    p1 = pd.DataFrame({"subject": sample["subject"].values, "rule": sample["procedure"].values, "llm": labels})
    p1.to_csv(os.path.join(args.output_dir, "p1_procedure_check.csv"), index=False)

    # Baseline: random contracts, no flag shown
    base_idx = df.sample(min(args.baseline, len(df)), random_state=1).index
    base = list(pool.map(lambda i: judge(df, i), base_idx))

    # Each contract-level metric: a sample of its firing contracts
    rows = []
    for m in METRICS.values():
        if m.buyer_level:
            continue
        firing = scores.index[scores[m.id] >= 1]
        picked = pd.Series(firing).sample(min(args.per_metric, len(firing)), random_state=2) if len(firing) else []
        reason_of = {i: next((r.split(": ", 1)[1] for r in scores.at[i, "reasons"].split("; ") if r.startswith(m.id + ":")), "") for i in picked}
        for i, verdict in zip(picked, pool.map(lambda i: judge(df, i, m.id, reason_of[i]), picked)):
            rows.append({"metric": m.id, "id": df.at[i, "id"], **verdict})
    judged = pd.DataFrame(rows)
    judged.to_csv(os.path.join(args.output_dir, "metric_judgements.csv"), index=False)
    pd.DataFrame([{"id": df.at[i, "id"], **v} for i, v in zip(base_idx, base)]).to_csv(
        os.path.join(args.output_dir, "baseline_judgements.csv"), index=False)
    scores.assign(id=df["id"]).to_pickle(os.path.join(args.output_dir, "scores.pkl"))
    print("done:", len(judged), "metric judgements,", len(base), "baseline judgements")


if __name__ == "__main__":
    main()
