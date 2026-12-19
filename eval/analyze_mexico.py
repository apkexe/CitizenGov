"""
Precision of the risk metrics on Mexican sanctioned-supplier labels: chosen on 2011–2016, reported on 2017–2022.

Usage:
    python eval/analyze_mexico.py <mexico_scores.parquet> <processed_data_dir> <output_dir>
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.risk.metrics import METRICS

LABEL = "sanctionedB_I_all"
SELECTION_YEARS, TEST_YEARS = (2011, 2016), (2017, 2022)
CRI_FLAGS = ["rf_submission_period", "rf_decision_period", "rf_procedure_type", "rf_bl_conformity",
             "rf_buyer_dependence", "rf_single_bidder"]


def precision_at(score: pd.Series, label: pd.Series, fraction: float) -> float:
    """Expected precision of the top `fraction` of contracts by score, ties broken at random."""
    k = max(1, int(round(fraction * len(score))))
    order = score.sort_values(ascending=False, kind="stable")
    cutoff = order.iloc[k - 1]
    above = order > cutoff
    tied = order == cutoff
    take_tied = k - above.sum()
    positives = label[order.index]
    return float((positives[above].sum() + positives[tied].mean() * take_tied) / k)


def wilson(hits: int, n: int, z: float = 1.96) -> tuple:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (np.nan, np.nan)
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def flag_stats(fires: pd.Series, label: pd.Series) -> dict:
    n = int(fires.sum())
    if n == 0:
        return {"flagged": 0, "coverage": 0.0, "precision": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "lift": np.nan, "p_value": np.nan}
    hit = int(label[fires].sum())
    table = [[hit, n - hit], [int(label[~fires].sum()), int((~fires).sum() - label[~fires].sum())]]
    low, high = wilson(hit, n)
    return {"flagged": n, "coverage": n / len(fires), "precision": hit / n, "ci_low": low, "ci_high": high,
            "lift": hit / n / label.mean(), "p_value": fisher_exact(table, alternative="greater")[1]}


def gate_candidates(part: pd.DataFrame) -> dict:
    """Candidate audit gates built from the metrics that beat the base rate on their own."""
    f = {m: (part[m] >= (0.5 if m in ("N1", "N2") else 1)).fillna(False) for m in ["N1", "N2", "A5", "C4", "A6", "B1", "B2", "A3", "A3c", "P5", "OLD"]}
    gates = {m: f[m] for m in f}
    for a in ["A5", "C4", "A6", "B1", "B2", "A3", "A3c", "P5", "OLD"]:
        gates[f"N1 and {a}"] = f["N1"] & f[a]
    for a, b in [("A5", "C4"), ("A5", "OLD"), ("C4", "OLD"), ("A5", "A3c")]:
        gates[f"N1 and ({a} or {b})"] = f["N1"] & (f[a] | f[b])
        gates[f"{a} or {b}"] = f[a] | f[b]
    return gates


def composite(scores: pd.DataFrame, ids) -> pd.Series:
    return scores[list(ids)].fillna(0).sum(axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scores")
    parser.add_argument("processed_dir")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    s = pd.read_parquet(args.scores)
    cri = pd.read_feather(os.path.join(args.processed_dir, "contracts2ml.feather"), columns=CRI_FLAGS)
    s["CRI"] = cri.iloc[s["row"].to_numpy()].mean(axis=1, skipna=True).to_numpy()
    base = pd.read_feather(os.path.join(args.processed_dir, "mxc11to22_base.feather"), columns=["RFC", "supplier_name_clean"])
    s["supplier"] = base["RFC"].where(base["RFC"].notna(), base["supplier_name_clean"]).astype(str).iloc[s["row"].to_numpy()].to_numpy()
    # Size baseline: how many contracts the supplier won that year
    s["VOLUME"] = s.groupby(["year", "supplier"])["row"].transform("size").astype(float)
    s[LABEL] = s[LABEL].astype(int)
    sel = s[s["year"].between(*SELECTION_YEARS)].reset_index(drop=True)
    test = s[s["year"].between(*TEST_YEARS)].reset_index(drop=True)
    metric_ids = [m for m in METRICS if m in s.columns and s[m].notna().any() and not METRICS[m].buyer_level]

    # 1. Each metric on its own: precision of the contracts it flags (score >= 1, or 0.5 for weak-only metrics)
    rows = []
    for m in metric_ids + ["OLD"]:
        threshold = 1 if (s[m] >= 1).any() else 0.5
        for name, part in [("selection", sel), ("test", test)]:
            rows.append({"metric": m, "split": name, "fires_at": threshold,
                         **flag_stats((part[m] >= threshold).fillna(False), part[LABEL])})
    single = pd.DataFrame(rows)
    single.to_csv(os.path.join(args.output_dir, "metric_precision.csv"), index=False)

    # 2. Rankings: precision among the top-ranked contracts
    fractions = [0.001, 0.01, 0.05]

    def ranking_row(name, sel_score, test_score):
        return {"ranking": name, **{f"sel_p@{f:.1%}": precision_at(sel_score, sel[LABEL], f) for f in fractions},
                **{f"test_p@{f:.1%}": precision_at(test_score, test[LABEL], f) for f in fractions}}

    ranks = [ranking_row("random (base rate)", pd.Series(0.0, index=sel.index), pd.Series(0.0, index=test.index)),
             ranking_row("old 3x rule", sel["OLD"], test["OLD"]),
             ranking_row("paper CRI (red-flag average)", sel["CRI"].fillna(0), test["CRI"].fillna(0)),
             ranking_row("all metrics (unweighted)", composite(sel, metric_ids), composite(test, metric_ids))]

    # 3. Greedy forward selection on the selection years, judged by precision of the top 1%
    chosen, best, steps = [], 0.0, []
    remaining = [m for m in metric_ids if single.query("metric == @m and split == 'selection'")["lift"].iloc[0] > 1]
    while remaining:
        trial = {m: precision_at(composite(sel, chosen + [m]), sel[LABEL], 0.01) for m in remaining}
        m, value = max(trial.items(), key=lambda kv: kv[1])
        if value <= best * 1.01:   # stop when the next metric no longer improves precision by at least 1%
            break
        chosen.append(m)
        remaining.remove(m)
        best = value
        steps.append({"added": m, "sel_p@1%": value, "test_p@1%": precision_at(composite(test, chosen), test[LABEL], 0.01),
                      "test_p@0.1%": precision_at(composite(test, chosen), test[LABEL], 0.001)})
    pd.DataFrame(steps).to_csv(os.path.join(args.output_dir, "forward_selection.csv"), index=False)
    ranks.append(ranking_row(f"selected composite ({', '.join(chosen)})", composite(sel, chosen), composite(test, chosen)))

    # 4. Ablation of the selected set on the test years
    ablation = [{"removed": m, "test_p@1%": precision_at(composite(test, [c for c in chosen if c != m]), test[LABEL], 0.01)}
                for m in chosen] if len(chosen) > 1 else []
    pd.DataFrame(ablation).to_csv(os.path.join(args.output_dir, "ablation.csv"), index=False)
    pd.DataFrame(ranks).to_csv(os.path.join(args.output_dir, "rankings.csv"), index=False)

    # 5. Audit gates, chosen on the selection years only (best precision among gates flagging
    #    at least 0.05% of contracts), then measured on the test years, on all suppliers and on
    #    suppliers never seen in the selection years.
    sel_gates, test_gates = gate_candidates(sel), gate_candidates(test)
    unseen = ~test["supplier"].isin(set(sel["supplier"]))
    gate_rows = []
    for g in sel_gates:
        row = {"gate": g, **{f"sel_{k}": v for k, v in flag_stats(sel_gates[g], sel[LABEL]).items()}}
        row.update({f"test_{k}": v for k, v in flag_stats(test_gates[g], test[LABEL]).items()})
        row.update({f"unseen_{k}": v for k, v in flag_stats(test_gates[g][unseen], test.loc[unseen, LABEL]).items()})
        gate_rows.append(row)
    gates = pd.DataFrame(gate_rows).sort_values("sel_precision", ascending=False)
    gates.to_csv(os.path.join(args.output_dir, "gates.csv"), index=False)
    eligible = gates[gates["sel_coverage"] >= 0.0005]
    chosen_gate = eligible.iloc[0]["gate"]
    print(f"gate chosen on the selection years: {chosen_gate}")
    print(gates.head(12)[["gate", "sel_precision", "sel_coverage", "test_precision", "test_ci_low", "test_ci_high",
                          "test_lift", "unseen_flagged", "unseen_precision", "unseen_lift"]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    # 6. Is N1 more than supplier size? The volume baseline flags the same share of contracts.
    n1_share = (test["N1"] >= 0.5).mean()
    volume_top = test["VOLUME"] >= test["VOLUME"].quantile(1 - n1_share)
    size = pd.DataFrame([{"rule": "N1 (network core)", **flag_stats((test["N1"] >= 0.5).fillna(False), test[LABEL])},
                         {"rule": f"top {n1_share:.1%} by supplier volume", **flag_stats(volume_top, test[LABEL])},
                         {"rule": "N1 among the volume top", **flag_stats(volume_top & (test["N1"] >= 0.5), test[LABEL])},
                         {"rule": "volume top without N1", **flag_stats(volume_top & ~(test["N1"] >= 0.5), test[LABEL])}])
    size.to_csv(os.path.join(args.output_dir, "size_baseline.csv"), index=False)
    print(size[["rule", "flagged", "precision", "ci_low", "ci_high", "lift"]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    print(f"base rate: selection {sel[LABEL].mean():.4f} ({len(sel)}), test {test[LABEL].mean():.4f} ({len(test)})")
    print(pd.DataFrame(ranks).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(pd.DataFrame(steps).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
