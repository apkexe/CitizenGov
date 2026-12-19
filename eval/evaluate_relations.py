"""
Do official-vendor name matches beat chance? The real rate is compared with signers shuffled within
the ministry, and within the issuing unit (which controls for regional surnames).

Usage:
    python eval/evaluate_relations.py [leads.csv]
"""
import csv
import os
import sys
from functools import lru_cache

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.data_ingestion.embeddings import VectorStore
from app.relations import SAME_NAME, SAME_SURNAME, first_name_keys, name_match, signed_awards, vendor_signer_pairs

SHUFFLES = 200


def shuffle_signers(awards, group: str, rng):
    """The awards' officials, shuffled among the awards of the same group."""
    last, first = awards["last"].to_numpy().copy(), awards["first"].to_numpy().copy()
    for rows in awards.groupby(group).indices.values():
        order = rng.permutation(rows)
        last[rows], first[rows] = last[order], first[order]
    return last, first


def main(leads_path: str):
    contracts = VectorStore().list_contracts()
    unit_of = {c["id"]: c["unit_ids"].split(",")[0] for c in contracts}
    awards = signed_awards(c for c in contracts if c["status"] != "REVOKED")
    awards["unit"] = awards["id"].map(unit_of)
    first_names = first_name_keys(awards)

    @lru_cache(maxsize=None)
    def match(last: str, first: str, vendor: str) -> str:
        return name_match(last, first, vendor, first_names)

    def rates(last, first, vendors):
        found = [match(a, b, v) for a, b, v in zip(last, first, vendors)]
        return np.mean([f == SAME_NAME for f in found]), np.mean([f != "" for f in found])

    real_name, real_any = rates(awards["last"], awards["first"], awards["vendor"])
    print(f"{len(awards):,} signed awards with a contractor, {awards['signer_id'].nunique():,} officials, "
          f"{awards['afm'].nunique():,} vendors")
    print(f"Real pairs:      same name {100 * real_name:.3f}%  any name match {100 * real_any:.3f}%")

    rng = np.random.default_rng(0)
    for group in ("organization", "unit"):
        shuffled, moved = [], []
        for _ in range(SHUFFLES):
            last, first = shuffle_signers(awards, group, rng)
            shuffled.append(rates(last, first, awards["vendor"]))
            moved.append(np.mean(last + first != awards["last"].to_numpy() + awards["first"].to_numpy()))
        name, any_ = np.array(shuffled).T
        print(f"Shuffled within {group} ({100 * np.mean(moved):.0f}% of awards get another official): "
              f"same name {100 * name.mean():.3f}% (95% {100 * np.quantile(name, .025):.3f}–{100 * np.quantile(name, .975):.3f}%), "
              f"any {100 * any_.mean():.3f}% (95% {100 * np.quantile(any_, .025):.3f}–{100 * np.quantile(any_, .975):.3f}%); "
              f"real any-match rate is {real_any / any_.mean():.1f}x, above {100 * (any_ < real_any).mean():.1f}% of shuffles")

    pairs = vendor_signer_pairs(awards)
    leads = pairs[pairs["name_match"] != ""]
    print(f"\nPairs: {len(pairs):,}; with a name match: {len(leads):,} "
          f"({(leads['name_match'] == SAME_NAME).sum()} same name, {(leads['name_match'] == SAME_SURNAME).sum()} same surname); "
          f"signed by political leadership: {int(leads['political'].sum())}")
    with open(leads_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["match", "signer", "position", "organization", "vendor", "afm", "awards", "total",
                         "share_of_signer", "share_of_vendor"])
        for p in leads.itertuples():
            writer.writerow([p.name_match, p.signer, p.position, p.organization, p.vendor, p.afm, p.awards,
                             round(p.total, 2), round(p.share_of_signer, 3), round(p.share_of_vendor, 3)])
    print(f"Leads -> {leads_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "relations_leads.csv")
