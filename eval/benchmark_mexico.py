"""
Score the risk metrics on Mexican federal contracts labelled with sanctioned suppliers
(Medina-Hernández, Kertész & Fazekas, Sci Rep 2026; github.com/mmedina-hdez/detecting_corruption_mexico).
Mapped as: supply type -> market, purchasing unit -> buyer, RFC -> supplier and founding date.

Usage:
    python eval/benchmark_mexico.py <processed_data_dir> <output_dir> [--years 2011-2022]
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.risk.metrics import METRICS, score_contracts

LABEL = "sanctionedB_I_all"
MEXICO_ELECTIONS = pd.to_datetime(["2012-07-01", "2015-06-07", "2018-07-01", "2021-06-06"])
MEXICO_GOVERNMENT_CHANGES = pd.to_datetime(["2012-12-01", "2018-12-01"])
PROCEDURES = {"direct": "direct", "direct_failed_open": "negotiated", "at_least_three": "framework",
              "open": "competitive", "other": "unknown"}
MARKETS = {"goods": "01000000", "services": "02000000", "works": "03000000"}
# Metrics that need data Mexico does not publish (titles, signers, ΚΗΜΔΗΣ, Greek ΑΦΜ, links, ΓΕΜΗ persons)
NOT_APPLICABLE = {"P3", "T5", "T6", "T7", "B5", "G1", "G2", "S12", "A7", "A8",
                  "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "N4", "N5", "N6", "N7", "N8", "N9", "N11", "C3"}


def rfc_incorporation(rfc: str) -> str:
    """Incorporation date encoded in a company's (12-character) RFC, as an ISO date."""
    if not isinstance(rfc, str) or len(rfc) != 12 or not rfc[3:9].isdigit():
        return ""
    yy, mm, dd = int(rfc[3:5]), int(rfc[5:7]), int(rfc[7:9])
    try:
        return pd.Timestamp(year=(2000 + yy) if yy <= 25 else (1900 + yy), month=mm, day=dd).date().isoformat()
    except ValueError:
        return ""


def load(processed: str, years) -> pd.DataFrame:
    raw = pd.read_feather(os.path.join(processed, "mxc11to22_base.feather"), columns=[
        "contract_code", "contract_year", "purchasing_unit_id", "RFC", "supplier_name_clean", "procedure_type_fixed",
        "legal_fundament_simplified", "supply_type", "contract_price_mx", "contract_initial_date", "contract_signature_date"])
    raw[LABEL] = pd.read_feather(os.path.join(processed, "contracts2ml.feather"), columns=[LABEL])[LABEL].values
    raw["row"] = np.arange(len(raw))
    return raw[raw["contract_year"].between(*years)].reset_index(drop=True)


def frame(raw: pd.DataFrame) -> pd.DataFrame:
    supplier = raw["RFC"].where(raw["RFC"].notna(), raw["supplier_name_clean"]).astype(str)
    issue = pd.to_datetime(raw["contract_signature_date"]).fillna(pd.to_datetime(raw["contract_initial_date"]))
    issue = issue.fillna(pd.to_datetime(raw["contract_year"].astype(str) + "-07-01"))
    market = raw["supply_type"].map(MARKETS).fillna("")
    df = pd.DataFrame({
        "id": raw["row"].astype(str), "issue": issue, "publish": pd.NaT,
        "amount": raw["contract_price_mx"].astype(float),
        "afm": supplier, "n_afm": 1, "contractor": raw["supplier_name_clean"].astype(str),
        "organization": raw["purchasing_unit_id"].astype(str), "unit": raw["purchasing_unit_id"].astype(str), "signer": "",
        "cpv": market, "atype": raw["supply_type"].fillna(""), "works": raw["supply_type"] == "works",
        "subject": "", "procedure": raw["procedure_type_fixed"].map(PROCEDURES).fillna("unknown"),
        "adam": "", "corrected": False, "company_start_date": raw["RFC"].map(rfc_incorporation), "profiles": None,
    })
    df["afms"] = df["afm"].map(lambda a: [a])
    df["related"] = [[] for _ in range(len(df))]
    for level, n in [("cpv_div", 2), ("cpv_grp", 3), ("cpv_cls", 4), ("cpv_cat", 5)]:
        df[level] = df["cpv"].str[:n]
    df["year"] = df["issue"].dt.year
    # Direct-award ceiling per buyer-year: 99th percentile of its Art. 42 awards (≥ 20), else the year's median ceiling
    art42 = raw["legal_fundament_simplified"] == "art42"
    by_unit = df[art42].groupby(["unit", "year"])["amount"].agg(["size", lambda a: a.quantile(0.99)])
    by_unit.columns = ["n", "ceiling"]
    year_default = by_unit[by_unit["n"] >= 20].groupby(level="year")["ceiling"].median()
    ceiling = df.join(by_unit[by_unit["n"] >= 20]["ceiling"], on=["unit", "year"])["ceiling"]
    ceiling = ceiling.fillna(df["year"].map(year_default)).fillna(df["amount"].median())
    df["ceiling_gross"] = df["ceiling_net"] = ceiling
    df["direct"] = df["procedure"].isin(["direct", "negotiated"])
    df.attrs.update(elections=MEXICO_ELECTIONS, government_changes=MEXICO_GOVERNMENT_CHANGES)
    return df


def old_rule(df: pd.DataFrame) -> pd.Series:
    """CitizenGov's original gate: amount > 3x the leave-one-out mean of its market and > a 10k floor
    (here the 10k EUR floor is replaced by the median Art. 42 ceiling)."""
    total = df.groupby("atype")["amount"].transform("sum")
    n = df.groupby("atype")["amount"].transform("size")
    peer_mean = (total - df["amount"]) / (n - 1).clip(lower=1)
    return ((df["amount"] > 3 * peer_mean) & (df["amount"] > df["ceiling_gross"].median())).astype(float)


def score_year(window: pd.DataFrame, year: int, out_path: str) -> str:
    """Score `year` with the previous year as history, so trailing windows see across January."""
    started = time.time()
    df = frame(window)
    scores = score_contracts(df, [m for m in METRICS if m not in NOT_APPLICABLE])
    keep = (window["contract_year"] == year).values
    part = scores[keep].drop(columns=["flags", "reasons"]).copy()
    part["row"] = window.loc[keep, "row"].values
    part[LABEL] = window.loc[keep, LABEL].values
    part["year"] = year
    part["OLD"] = old_rule(df)[keep].values
    part.to_parquet(out_path)
    return f"{year}: {keep.sum()} contracts scored in {time.time() - started:.0f}s"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("processed_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--years", default="2011-2022")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    first, last = map(int, args.years.split("-"))
    raw = load(args.processed_dir, (first - 1, last))
    paths = {y: os.path.join(args.output_dir, f"scores_{y}.parquet") for y in range(first, last + 1)}
    todo = [y for y, path in paths.items() if not os.path.exists(path)]   # finished years are kept
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(score_year, raw[raw["contract_year"].between(y - 1, y)].reset_index(drop=True), y, paths[y]) for y in todo]
        for job in as_completed(jobs):
            print(job.result(), flush=True)
    result = pd.concat([pd.read_parquet(path) for path in paths.values()], ignore_index=True)
    result.to_parquet(os.path.join(args.output_dir, "mexico_scores.parquet"))
    print("saved", len(result), "rows", flush=True)


if __name__ == "__main__":
    main()
