"""
Do officials' names match their vendors more often than chance? Compared: the vendor's name, and
each of the vendor's ΓΕΜΗ owners and board members. The real rate is set against officials shuffled
within the ministry, and within the issuing unit (which controls for regional surnames).

Usage:
    python eval/evaluate_relations.py [leads_dir]
"""
import csv
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.data_ingestion.embeddings import VectorStore
from app.relations import (SAME_NAME, SAME_SURNAME, company_profiles, first_name_keys, name_match,
                           registry_match, registry_matches, signed_awards, vendor_signer_pairs)

SHUFFLES = 200


def shuffle_signers(awards, group: str, rng):
    """The awards' officials, shuffled among the awards of the same group."""
    last, first = awards["last"].to_numpy().copy(), awards["first"].to_numpy().copy()
    for rows in awards.groupby(group).indices.values():
        order = rng.permutation(rows)
        last[rows], first[rows] = last[order], first[order]
    return last, first


def compare(title: str, awards, match):
    """Print the real match rate and the rates with officials shuffled; match(last, first, row index)."""
    def rates(last, first):
        found = [match(a, b, i) for i, (a, b) in enumerate(zip(last, first))]
        return np.mean([f == SAME_NAME for f in found]), np.mean([f != "" for f in found])

    real_name, real_any = rates(awards["last"].to_numpy(), awards["first"].to_numpy())
    print(f"\n{title}: {len(awards):,} signed awards")
    print(f"  real pairs: same name {100 * real_name:.3f}%, any match {100 * real_any:.3f}%")
    rng = np.random.default_rng(0)
    for group in ("organization", "unit"):
        shuffled = np.array([rates(*shuffle_signers(awards, group, rng)) for _ in range(SHUFFLES)])
        name, any_ = shuffled.T
        print(f"  shuffled within {group}: same name {100 * name.mean():.3f}% (95% {100 * np.quantile(name, .025):.3f}–"
              f"{100 * np.quantile(name, .975):.3f}%), any {100 * any_.mean():.3f}% (95% {100 * np.quantile(any_, .025):.3f}–"
              f"{100 * np.quantile(any_, .975):.3f}%); real any is {real_any / any_.mean():.1f}x, "
              f"above {100 * (any_ < real_any).mean():.1f}% of shuffles")


def day(timestamp_ms: int) -> str:
    return datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc).date().isoformat()


def main(leads_dir: str):
    contracts = VectorStore().list_contracts()
    unit_of = {c["id"]: c["unit_ids"].split(",")[0] for c in contracts}
    awards = signed_awards(c for c in contracts if c["status"] != "REVOKED")
    awards["unit"] = awards["id"].map(unit_of)
    first_names = first_name_keys(awards)
    profiles = company_profiles(contracts)
    print(f"{len(awards):,} signed awards with a contractor, {awards['signer_id'].nunique():,} officials, "
          f"{awards['afm'].nunique():,} vendors")

    vendors = awards["vendor"].to_numpy()
    by_name = lru_cache(maxsize=None)(lambda last, first, vendor: name_match(last, first, vendor, first_names))
    compare("Official's name in the vendor's name", awards, lambda last, first, i: by_name(last, first, vendors[i]))

    with_persons = awards[awards["afm"].map(lambda a: bool(profiles.get(a, {}).get("persons")))].reset_index(drop=True)
    afms = with_persons["afm"].to_numpy()
    by_registry = lru_cache(maxsize=None)(lambda last, first, afm: registry_match(last, first, profiles[afm], first_names))
    compare("Official's name among the vendor's ΓΕΜΗ owners and board members", with_persons,
            lambda last, first, i: by_registry(last, first, afms[i]))

    pairs = vendor_signer_pairs(awards)
    os.makedirs(leads_dir, exist_ok=True)
    rows = []
    for p in pairs.itertuples():
        for person in registry_matches(p.last, p.first, profiles.get(p.afm, {}), first_names):
            during = person["from"] <= day(p.until) and (not person["to"] or person["to"] >= day(p.since))
            rows.append([person["match"], p.signer, p.position, p.organization, p.vendor, p.afm, person["name"],
                         person["role"], person["from"], person["to"], during, p.awards, round(p.total, 2),
                         day(p.since), day(p.until), round(p.share_of_signer, 3), round(p.share_of_vendor, 3)])
    with open(os.path.join(leads_dir, "relations_gemi_leads.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["match", "signer", "position", "organization", "vendor", "afm", "person", "role", "from", "to",
                         "role_during_awards", "awards", "total", "first_award", "last_award",
                         "share_of_signer", "share_of_vendor"])
        writer.writerows(rows)
    labels = ", ".join(f"{n} «{label}»" for label, n in Counter(r[0] for r in rows).most_common())
    print(f"\nΓΕΜΗ leads: {len(rows)} person matches ({labels}), "
          f"{sum(r[10] for r in rows)} with the role held during the awards; "
          f"{sum(p.political for p in pairs.itertuples() if any(r[1] == p.signer and r[5] == p.afm for r in rows))} pairs "
          f"signed by the political leadership")

    leads = pairs[pairs["name_match"] != ""]
    with open(os.path.join(leads_dir, "relations_leads.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["match", "signer", "position", "organization", "vendor", "afm", "awards", "total",
                         "share_of_signer", "share_of_vendor"])
        for p in leads.itertuples():
            writer.writerow([p.name_match, p.signer, p.position, p.organization, p.vendor, p.afm, p.awards,
                             round(p.total, 2), round(p.share_of_signer, 3), round(p.share_of_vendor, 3)])
    print(f"Vendor-name leads: {len(leads)} pairs ({(leads['name_match'] == SAME_NAME).sum()} same name, "
          f"{(leads['name_match'] == SAME_SURNAME).sum()} same surname). Files in {leads_dir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
