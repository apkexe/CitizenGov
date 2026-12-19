"""
Procurement risk metrics computed over the whole contract corpus.

Each metric scores every contract 1 (fires), 0.5 (weak signal), 0 (clear) or NaN
(not applicable), with a reason wherever it fires. IDs follow the CitizenGov research
report "Procurement fraud red flag metrics" (themes P, T, A, S, B, N, G, C).
Metrics marked buyer_level describe a buyer, not a contract, and are not used in the
contract score.
"""
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from app.risk.features import ELECTIONS, GOVERNMENT_CHANGES, KIMDIS_MIN, valid_afm
from app.text_utils import normalize

Result = Tuple[pd.Series, pd.Series]  # (score, reason) aligned to the frame's index


@dataclass(frozen=True)
class Metric:
    id: str
    theme: str
    title: str
    fn: Callable[[pd.DataFrame], Result]
    buyer_level: bool = False


METRICS: Dict[str, Metric] = {}


def metric(id: str, theme: str, title: str, buyer_level: bool = False):
    def register(fn):
        METRICS[id] = Metric(id, theme, title, fn, buyer_level)
        return fn
    return register


# ── helpers ───────────────────────────────────────────────────────────────────────
def _empty(df: pd.DataFrame, value=0.0) -> Result:
    return pd.Series(value, index=df.index, dtype=float), pd.Series("", index=df.index)


def _upper_fence(values: pd.Series) -> float:
    q1, q3 = values.quantile([0.25, 0.75])
    return q3 + 1.5 * (q3 - q1)


def _eur(x: float) -> str:
    return f"€{x:,.0f}"


def _near(amount: float, ceiling: float, low: float) -> bool:
    return low * ceiling <= amount <= ceiling


def near_ceiling(df: pd.DataFrame, low: float = 0.9) -> pd.Series:
    """Amount within [low·T, T] of the gross or the net direct-award ceiling."""
    return ((df["amount"] >= low * df["ceiling_gross"]) & (df["amount"] <= df["ceiling_gross"])) | (
        (df["amount"] >= low * df["ceiling_net"]) & (df["amount"] <= df["ceiling_net"]))


GENERIC_WORDS = set(normalize(
    "απόφαση ανάθεσης ανάθεση απευθείας για την τον της του των τις και με σε από στο στη στην "
    "προμήθεια προμήθειας παροχή παροχής υπηρεσιών υπηρεσίας σύμβαση σύμβασης έτους ανάγκες αναγκών "
    "κάλυψη κάλυψης δαπάνη δαπάνης"
).split())


def _tokens(subject: str) -> frozenset:
    return frozenset(w for w in normalize(subject).replace(",", " ").split() if len(w) > 2 and w not in GENERIC_WORDS)


def _similar(a: pd.Series, b: pd.Series) -> bool:
    """Same object: same CPV class when both have one, otherwise overlapping subject words."""
    if a["cpv_cls"] and b["cpv_cls"]:
        return a["cpv_cls"] == b["cpv_cls"]
    ta, tb = _tokens(a["subject"]), _tokens(b["subject"])
    return bool(ta and tb) and len(ta & tb) / len(ta | tb) >= 0.5


def _trailing_count(df: pd.DataFrame, mask: pd.Series, keys: List[str], days: int) -> pd.Series:
    """For rows in mask: how many mask rows with the same keys fall within the trailing window."""
    counts = pd.Series(0, index=df.index)
    sub = df[mask].sort_values("issue")
    for _, group in sub.groupby(keys):
        dates = group["issue"].values
        starts = np.searchsorted(dates, dates - np.timedelta64(days, "D"), side="left")
        counts.loc[group.index] = np.arange(len(group)) - starts + 1
    return counts


# ── P: competition and procedure ──────────────────────────────────────────────────
@metric("P1", "P", "Non-competitive procedure (from the subject text)")
def p1(df):
    score = df["procedure"].map({"direct": 1.0, "negotiated": 1.0, "framework": 0.5, "competitive": 0.0})
    reason = df["procedure"].where(score > 0, "").map(lambda p: f"procedure: {p}" if p else "")
    return score.astype(float), reason


@metric("P2", "P", "Buyer with an outlying non-competitive share")
def p2(df):
    score, reason = _empty(df)
    units = df.groupby("unit").filter(lambda g: len(g) >= 10).groupby("unit")
    share = units.apply(lambda g: g.loc[g["direct"], "amount"].sum() / max(g["amount"].sum(), 1))
    if share.empty:
        return score, reason
    fence = min(_upper_fence(share), 0.99)
    for unit in share[share > fence].index:
        rows = df.index[(df["unit"] == unit) & df["direct"]]
        score[rows] = 1.0
        reason[rows] = f"buyer awards {share[unit]:.0%} of value without competition (peer fence {fence:.0%})"
    return score, reason


@metric("P3", "P", "Urgency procedure for a recurring need")
def p3(df):
    urgent = df["subject"].map(normalize).str.contains(r"κατεπειγ|αρθρ(?:ο|ου) 32\b", regex=True)
    recurring = df["cpv"].str.startswith(("909", "50"))
    fires = urgent & recurring
    return fires.astype(float), fires.map({True: "urgent/Art. 32 procedure for cleaning or maintenance", False: ""})


@metric("P4", "P", "Switch from competitive to direct awards")
def p4(df):
    score, reason = _empty(df)
    middle = df["issue"].min() + (df["issue"].max() - df["issue"].min()) / 2
    half = np.where(df["issue"] < middle, "first", "second")
    for (unit, div), g in df.assign(half=half).groupby(["unit", "cpv_div"]):
        if not div:
            continue
        shares = {}
        for h, gh in g.groupby("half"):
            if len(gh) >= 3:
                shares[h] = gh.loc[gh["direct"], "amount"].sum() / max(gh["amount"].sum(), 1)
        if len(shares) == 2 and shares["second"] - shares["first"] >= 0.5:
            rows = g.index[(g["half"] == "second") & g["direct"]]
            score[rows] = 1.0
            reason[rows] = f"direct-award share in CPV {div} rose from {shares['first']:.0%} to {shares['second']:.0%}"
    return score, reason


@metric("P5", "P", "Repeat direct awards to the same supplier")
def p5(df):
    mask = df["direct"] & (df["afm"] != "")
    counts = _trailing_count(df, mask, ["unit", "afm"], 365)
    fires = counts >= 3
    return fires.astype(float), counts.where(fires).map(lambda n: f"{n:.0f} direct awards from this buyer to this supplier within 12 months" if n == n else "")


@metric("P6", "P", "Works direct award within 12 months of another (legal limit)")
def p6(df):
    mask = df["works"] & df["direct"] & (df["afm"] != "")
    counts = _trailing_count(df, mask, ["organization", "afm"], 365)
    fires = counts >= 2
    return fires.astype(float), fires.map({True: "second works direct award to the same contractor by the same authority within 12 months (Art. 118)", False: ""})


@metric("P7", "P", "Consortium award in a market where consortia are unusual")
def p7(df):
    score, reason = _empty(df)
    consortium = df["n_afm"] >= 2
    rate = df.groupby(["cpv_div", "year"])["n_afm"].apply(lambda n: (n >= 2).mean())
    rate = rate[rate.index.get_level_values(0) != ""]
    if rate.empty:
        return score, reason
    fence = _upper_fence(rate)
    for (div, year), r in rate[rate > fence].items():
        rows = df.index[consortium & (df["cpv_div"] == div) & (df["year"] == year)]
        score[rows] = 1.0
        reason[rows] = f"consortium award; consortia are {r:.0%} of CPV {div} awards"
    return score, reason


# ── T: timing ─────────────────────────────────────────────────────────────────────
@metric("T1", "T", "Year-end award")
def t1(df):
    late_december = (df["issue"].dt.month == 12) & (df["issue"].dt.day >= 15)
    score = late_december.astype(float) * 0.5
    december = df.groupby("unit").apply(lambda g: g.loc[g["issue"].dt.month == 12, "amount"].sum() / max(g["amount"].sum(), 1))
    december = december[df.groupby("unit").size() >= 10]
    if not december.empty:
        heavy = december[december > _upper_fence(december)].index
        score[late_december & df["unit"].isin(heavy)] = 1.0
    return score, late_december.map({True: "issued in the last two weeks of December", False: ""})


@metric("T2", "T", "Award within 90 days before a national election")
def t2(df):
    fires = pd.Series(False, index=df.index)
    for election in df.attrs.get("elections", ELECTIONS):
        fires |= (df["issue"] < election) & (df["issue"] >= election - pd.Timedelta(days=90))
    return fires.astype(float), fires.map({True: "issued within 90 days before a national election", False: ""})


@metric("T3", "T", "Surprise winner after a change of government")
def t3(df):
    score, reason = _empty(df, np.nan)
    for change in df.attrs.get("government_changes", GOVERNMENT_CHANGES):
        before = df[(df["issue"] < change) & (df["issue"] >= change - pd.Timedelta(days=540))]
        after = df[(df["issue"] >= change) & (df["issue"] < change + pd.Timedelta(days=540))]
        if before.empty or after.empty:
            continue
        score[after.index] = 0.0
        share_before = before.groupby(["organization", "afm"])["amount"].sum() / before.groupby("organization")["amount"].sum()
        share_after = after.groupby(["organization", "afm"])["amount"].sum() / after.groupby("organization")["amount"].sum()
        jump = share_after.sub(share_before, fill_value=0)
        jump = jump[jump.index.get_level_values(1) != ""]
        for (org, afm), j in jump[jump >= jump.quantile(0.99)].items():
            rows = after.index[(after["organization"] == org) & (after["afm"] == afm)]
            score[rows] = 1.0
            reason[rows] = f"supplier's share of the ministry's spending rose by {j:.0%} after the change of government"
    return score, reason


@metric("T4", "T", "Burst of awards for the same object in one week")
def t4(df):
    score, reason = _empty(df)
    week = df["issue"].dt.to_period("W").astype(str)
    keyed = df.assign(week=week)[df["cpv_grp"] != ""]
    weekly = keyed.groupby(["unit", "cpv_grp", "week"]).size()
    for unit, w in weekly.groupby(level=0):
        limit = max(5, w.quantile(0.75) + 3 * (w.quantile(0.75) - w.quantile(0.25)))
        for (_, grp, wk), n in w[w >= limit].items():
            rows = keyed.index[(keyed["unit"] == unit) & (keyed["cpv_grp"] == grp) & (keyed["week"] == wk)]
            score[rows] = 1.0
            reason[rows] = f"{n} awards for CPV {grp} by this buyer in one week"
    return score, reason


@metric("T5", "T", "Late publication")
def t5(df):
    delay = (df["publish"] - df["issue"]).dt.total_seconds() / 86400
    p95 = delay.groupby(df["unit"]).transform(lambda d: d.quantile(0.95) if len(d) >= 10 else np.inf)
    fires = (delay > np.maximum(p95, 14)).fillna(False)
    return fires.astype(float), delay.where(fires).map(lambda d: f"published {d:.0f} days after issue" if d == d else "")


@metric("T6", "T", "Payment finalised before the award took effect")
def t6(df):
    fires = (df["related_payment"] < df["publish"]).fillna(False)
    return fires.astype(float), fires.map({True: "a linked payment finalisation (Β.2.2) predates the award's publication", False: ""})


@metric("T7", "T", "Long-serving signer keeps awarding the same supplier")
def t7(df):
    score, reason = _empty(df)
    for signer, g in df[(df["signer"] != "") & (df["afm"] != "")].groupby("signer"):
        tenure = (g["issue"].max() - g["issue"].min()).days
        if len(g) < 5 or tenure < 180:
            continue
        top_share = g["afm"].value_counts(normalize=True)
        top, share = top_share.index[0], top_share.iloc[0]
        if share >= 0.5:
            rows = g.index[g["afm"] == top]
            score[rows] = 1.0
            reason[rows] = f"{share:.0%} of this signer's {len(g)} awards over {tenure} days go to this supplier"
    return score, reason


# ── A: price and amount ───────────────────────────────────────────────────────────
@metric("A1", "A", "Buyer bunching just below the direct-award ceiling")
def a1(df):
    score, reason = _empty(df)
    for kind in ["gross", "net"]:
        t = df[f"ceiling_{kind}"]
        top = (df["amount"] >= 0.9 * t) & (df["amount"] <= t)
        below = (df["amount"] >= 0.7 * t) & (df["amount"] < 0.9 * t)
        national = top.sum() / max(below.sum(), 1)
        by_unit = pd.DataFrame({"top": top, "below": below, "unit": df["unit"]}).groupby("unit").sum()
        by_unit = by_unit[(by_unit["top"] + by_unit["below"]) >= 10]
        ratio = by_unit["top"] / by_unit["below"].clip(lower=1)
        for unit in ratio[(ratio >= 2 * national) & (by_unit["top"] >= 3)].index:
            rows = df.index[top & (df["unit"] == unit)]
            score[rows] = 1.0
            reason[rows] = f"buyer has {ratio[unit]:.1f}× as many awards just below the {kind} ceiling as just under that (national {national:.1f}×)"
    return score, reason


@metric("A2", "A", "Amount just below the direct-award ceiling")
def a2(df):
    strong = near_ceiling(df, 0.97)
    weak = near_ceiling(df, 0.9) & ~strong
    score = strong.astype(float) + weak.astype(float) * 0.5
    reason = pd.Series(np.where(score > 0, [f"{_eur(a)} is within 10% below the direct-award ceiling ({_eur(g)} gross / {_eur(n)} net)"
                                            for a, g, n in zip(df["amount"], df["ceiling_gross"], df["ceiling_net"])], ""), index=df.index)
    return score, reason


MAX_FOLLOWERS = 200
SPLITTING_COLUMNS = ["split_severity", "split_size", "split_near"]


def splitting_clusters(df: pd.DataFrame, window_days: int = 90) -> pd.DataFrame:
    """Awards from one buyer to one supplier for the same object within `window_days`, each at or
    below the gross ceiling and together above it. Returns per row: severity (Σ/T, 0 if none),
    cluster size and how many members sit just below the ceiling."""
    severity = np.zeros(len(df))
    size = np.zeros(len(df), dtype=int)
    n_near = np.zeros(len(df), dtype=int)
    near = near_ceiling(df, 0.9).to_numpy()
    positions = pd.Series(np.arange(len(df)), index=df.index)
    candidates = df[(df["afm"] != "") & (df["amount"] > 0) & (df["amount"] <= df["ceiling_gross"])
                    & (df["procedure"] != "competitive")].sort_values("issue")
    for _, group in candidates.groupby(["unit", "afm"], sort=False):
        if len(group) < 2:
            continue
        pos = positions[group.index].to_numpy()
        days = group["issue"].to_numpy().astype("datetime64[D]").astype(np.int64)
        amounts = group["amount"].to_numpy()
        ceilings = group["ceiling_gross"].to_numpy()
        classes = group["cpv_cls"].to_numpy()
        tokens = [_tokens(t) for t in group["subject"]] if not classes.all() else None
        ends = np.searchsorted(days, days + window_days, side="right")
        for i in range(len(group)):
            members = [i]
            # At most the next MAX_FOLLOWERS awards: past that a cluster is far above the ceiling anyway
            for j in range(i + 1, min(ends[i], i + 1 + MAX_FOLLOWERS)):
                if classes[i] and classes[j]:
                    same = classes[i] == classes[j]
                else:
                    a, b = tokens[i], tokens[j]
                    same = bool(a and b) and len(a & b) / len(a | b) >= 0.5
                if same:
                    members.append(j)
            if len(members) < 2:
                continue
            total = amounts[members].sum()
            ceiling = ceilings[members].max()
            if total > ceiling:
                rows = pos[members]
                better = total / ceiling > severity[rows]
                severity[rows[better]] = total / ceiling
                size[rows[better]] = len(members)
                n_near[rows[better]] = near[rows].sum()
    return pd.DataFrame({"split_severity": severity, "split_size": size, "split_near": n_near}, index=df.index)


def _splitting(df: pd.DataFrame) -> pd.DataFrame:
    """The splitting columns score_contracts adds, or computed here when a metric runs alone."""
    return df[SPLITTING_COLUMNS] if "split_severity" in df else splitting_clusters(df)


@metric("A3", "A", "Splitting: sub-threshold awards for the same object that together exceed the ceiling")
def a3(df):
    clusters = _splitting(df)
    fires = clusters["split_severity"] > 0
    reason = pd.Series([f"{s:.0f} awards to this supplier within 90 days for the same object total {v:.1f}× the ceiling"
                        if f else "" for f, s, v in zip(fires, clusters["split_size"], clusters["split_severity"])], index=df.index)
    return fires.astype(float), reason


@metric("A3c", "A", "Splitting at the ceiling: a split project with several pieces just below the limit")
def a3c(df):
    clusters = _splitting(df)
    fires = (clusters["split_severity"] > 0) & (clusters["split_near"] >= 2)
    reason = pd.Series([f"{n} of {s} same-object awards to this supplier within 90 days sit just below the ceiling (total {v:.1f}×)"
                        if f else "" for f, n, s, v in zip(fires, clusters["split_near"], clusters["split_size"], clusters["split_severity"])], index=df.index)
    return fires.astype(float), reason


@metric("A4", "A", "Annual direct awards for the same CPV class exceed the ceiling")
def a4(df):
    score, reason = _empty(df)
    direct = df[df["direct"] & (df["cpv_cls"] != "") & (df["amount"] <= df["ceiling_gross"])]
    totals = direct.groupby(["unit", "cpv_cls", "year"])["amount"].agg(["sum", "size"])
    ceiling = direct.groupby(["unit", "cpv_cls", "year"])["ceiling_gross"].max()
    hits = totals[(totals["sum"] >= ceiling) & (totals["size"] >= 3)]
    for (unit, cls, year), row in hits.iterrows():
        rows = direct.index[(direct["unit"] == unit) & (direct["cpv_cls"] == cls) & (direct["year"] == year)]
        score[rows] = 1.0
        reason[rows] = f"{row['size']:.0f} direct awards for CPV class {cls} in {year} total {_eur(row['sum'])}, above the ceiling"
    return score, reason


@metric("A5", "A", "Robust size outlier against peer contracts")
def a5(df):
    score, reason = _empty(df)
    x = np.log(df["amount"].where(df["amount"] > 0))
    peer_z = pd.Series(np.nan, index=df.index)
    for level in ["cpv_cat", "cpv_cls", "cpv_grp", "cpv_div"]:
        keys = [df[level], df["atype"]]
        n = x.groupby(keys).transform("count")
        median = x.groupby(keys).transform("median")
        mad = (x - median).abs().groupby(keys).transform("median")
        z = 0.6745 * (x - median) / mad.replace(0, np.nan)
        usable = peer_z.isna() & (n >= 20) & (df[level] != "")
        peer_z[usable] = z[usable]
    fires = (peer_z > 3.5) & (df["amount"] >= 10_000)
    score[fires] = 1.0
    reason[fires] = [f"amount {_eur(a)} is a robust outlier (z={z:.1f}) among peer contracts" for a, z in zip(df.loc[fires, "amount"], peer_z[fires])]
    return score, reason


@metric("A6", "A", "Small award followed by a much larger one to the same supplier")
def a6(df):
    score, reason = _empty(df)
    named = df[df["afm"] != ""].sort_values("issue")
    previous = named.groupby(["unit", "afm"])["amount"].shift()
    fires = (named["amount"] >= 3 * previous) & (named["amount"] >= named["ceiling_net"])
    rows = named.index[fires]
    score[rows] = 1.0
    reason[rows] = [f"{_eur(a)} after a previous award of {_eur(p)} to the same supplier" for a, p in zip(named.loc[rows, "amount"], previous[fires])]
    return score, reason


@metric("A7", "A", "Amendment raises the value, or lifts a direct award over the ceiling")
def a7(df):
    score, reason = _empty(df)
    by_id = df.set_index("id")
    for i, row in df[df["related"].map(len) > 0].iterrows():
        for ada in row["related"]:
            if ada not in by_id.index:
                continue
            prev = by_id.loc[ada]
            if prev["afm"] != row["afm"] or prev["issue"] > row["issue"] or not prev["amount"]:
                continue
            uplift = row["amount"] / prev["amount"] - 1
            if prev["amount"] <= row["ceiling_gross"] < row["amount"]:
                score[i], reason[i] = 1.0, f"linked award {ada} of {_eur(prev['amount'])} now {_eur(row['amount'])}, over the ceiling"
            elif 0.001 <= uplift <= 0.24:
                score[i], reason[i] = max(score[i], 0.5), f"value raised {uplift:.0%} over linked award {ada}"
    return score, reason


@metric("A8", "A", "Corrected decision (amount or contractor may have changed)")
def a8(df):
    return df["corrected"].astype(float) * 0.5, df["corrected"].map({True: "the published decision is a corrected version", False: ""})


def benford_mad(amounts: pd.Series) -> float:
    digits = amounts[amounts >= 10].astype(str).str.lstrip("0.").str[0].astype(int)
    observed = digits.value_counts(normalize=True).reindex(range(1, 10), fill_value=0)
    expected = pd.Series([math.log10(1 + 1 / d) for d in range(1, 10)], index=range(1, 10))
    return float((observed - expected).abs().mean())


@metric("A9", "A", "Buyer's amounts deviate from Benford's law", buyer_level=True)
def a9(df):
    score, reason = _empty(df, np.nan)
    for unit, g in df.groupby("unit"):
        if len(g) >= 300:
            mad = benford_mad(g["amount"])
            score[g.index] = 1.0 if mad > 0.015 else 0.0   # Nigrini's first-digit nonconformity limit
            reason[g.index] = f"buyer first-digit Benford MAD {mad:.3f}" if mad > 0.015 else ""
    return score, reason


@metric("A10", "A", "Buyer uses unusually many round amounts", buyer_level=True)
def a10(df):
    score, reason = _empty(df, np.nan)
    round_ = (df["amount"] % 1000 == 0) & (df["amount"] > 0)
    share = round_.groupby(df["unit"]).mean()[df.groupby("unit").size() >= 20]
    if share.empty:
        return score, reason
    fence = _upper_fence(share)
    for unit, s in share.items():
        rows = df.index[df["unit"] == unit]
        score[rows] = float(s > fence)
        reason[rows] = f"{s:.0%} of the buyer's amounts are round thousands" if s > fence else ""
    return score, reason


# ── S: supplier profile ───────────────────────────────────────────────────────────
@metric("S12", "S", "Invalid contractor tax ID")
def s12(df):
    invalid = df["afms"].map(lambda afms: any(not valid_afm(a) for a in afms))
    return invalid.astype(float), invalid.map({True: "contractor ΑΦΜ fails the check digit", False: ""})


@metric("S1", "S", "Contractor founded less than a year before the award (ΓΕΜΗ)")
def s1(df):
    from_profile = _profile(df).map(lambda p: (p or {}).get("start") or "") if "profiles" in df else ""
    start = pd.to_datetime(df["company_start_date"].where(df["company_start_date"] != "", from_profile).replace("", None))
    age = (df["issue"] - start).dt.days
    score = pd.Series(np.where(age.isna(), np.nan, (age < 365).astype(float)), index=df.index)
    return score, age.where(age < 365).map(lambda d: f"contractor founded {d:.0f} days before the award" if d == d else "")


@metric("S2", "S", "Large award to a newly founded contractor (ΓΕΜΗ)")
def s2(df):
    s1_score, _ = s1(df)
    p90 = df["amount"].groupby(df["cpv_div"]).transform(lambda a: a.quantile(0.9))
    fires = (s1_score == 1) & (df["amount"] > p90)
    score = s1_score.where(s1_score.isna(), fires.astype(float))
    return score, fires.map({True: "contractor under a year old wins an award above the P90 of its CPV division", False: ""})


def _profile(df: pd.DataFrame) -> pd.Series:
    """ΓΕΜΗ profile of each contract's (first) contractor: dict, {"found": False}, or None."""
    return pd.Series([(p or {}).get(a) if a else None for p, a in zip(df["profiles"], df["afm"])], index=df.index)


def _needs_registry(fn):
    """NaN for every contract when no ΓΕΜΗ profiles were fetched (no API key)."""
    def wrapped(df):
        if "profiles" not in df or df["profiles"].isna().all():
            return _empty(df, np.nan)
        return fn(df)
    wrapped.__doc__ = fn.__doc__
    return wrapped


COMPANY_FORMS = r"\b(?:Α\.?Ε\.?|Ε\.?Π\.?Ε\.?|Ι\.?Κ\.?Ε\.?|Ο\.?Ε\.?|Ε\.?Ε\.?|ΑΝΩΝΥΜΗ|ΜΟΝΟΠΡΟΣΩΠΗ|ΕΤΑΙΡΕΙΑ|ΕΤΑΙΡΙΑ|S\.?A\.?|LTD|IKE)\b"


@metric("S3", "S", "Contractor founded around a change of government (ΓΕΜΗ)")
@_needs_registry
def s3(df):
    profile = _profile(df)
    start = pd.to_datetime(profile.map(lambda p: (p or {}).get("start") or None))
    near = pd.Series(False, index=df.index)
    for change in GOVERNMENT_CHANGES:
        near |= ((start - change).abs() <= pd.Timedelta(days=365)) & (df["issue"] > change)
    score = near.astype(float).where(profile.notna())
    return score, near.map({True: "contractor founded within a year of a change of government and winning after it", False: ""})


@metric("S4", "S", "Contractor founded after the linked budget commitment (ΓΕΜΗ)")
@_needs_registry
def s4(df):
    profile = _profile(df)
    start = pd.to_datetime(profile.map(lambda p: (p or {}).get("start") or None))
    fires = (start > df["related_commitment"]).fillna(False)
    return fires.astype(float).where(profile.notna()), fires.map({True: "contractor founded after the linked budget commitment (Β.1.3)", False: ""})


@metric("S5", "S", "Contractor inactive at the award or dissolved soon after (ΓΕΜΗ)")
@_needs_registry
def s5(df):
    profile = _profile(df)
    inactive = profile.map(lambda p: bool(p and p.get("found") and p.get("active") is False))
    change = pd.to_datetime(profile.map(lambda p: (p or {}).get("status_change") or None))
    last_award = df.groupby("afm")["issue"].transform("max")
    at_award = inactive & (change < df["issue"])
    soon_after = inactive & (change >= last_award) & (change <= last_award + pd.Timedelta(days=730))
    score = (at_award.astype(float)).where(profile.notna())
    score[soon_after & ~at_award] = 0.5
    reason = pd.Series(np.select([at_award, soon_after], ["contractor was not active in ΓΕΜΗ at the award",
                                                          "contractor stopped being active within two years of its last award"], ""), index=df.index)
    return score, reason


@metric("S6", "S", "Company-form contractor missing from ΓΕΜΗ")
@_needs_registry
def s6(df):
    profile = _profile(df)
    looked_up = profile.notna()
    company_name = df["contractor"].str.upper().str.contains(COMPANY_FORMS, regex=True)
    fires = looked_up & profile.map(lambda p: p is not None and p.get("found") is False) & company_name
    return fires.astype(float).where(looked_up), fires.map({True: "contractor's name has a company form but its ΑΦΜ is not in ΓΕΜΗ", False: ""})


@metric("S8", "S", "Partnership-type company with no disclosed owners (ΓΕΜΗ)")
@_needs_registry
def s8(df):
    profile = _profile(df)
    partnership = profile.map(lambda p: bool(p and p.get("found")) and any(
        form in normalize(p.get("legal_type", "")) for form in ("ομορρυθμ", "ετερορρυθμ", "περιορισμενης ευθυνης", "ιδιωτικη κεφαλαιουχικη")))
    no_owners = profile.map(lambda p: bool(p and p.get("found")) and not any(x.get("percentage") for x in p.get("persons", [])))
    fires = partnership & no_owners
    return fires.astype(float).where(profile.notna()), fires.map({True: "no owner with an ownership share is disclosed for this partnership-type company", False: ""})


@metric("S10", "S", "Owner or director change shortly before the award (ΓΕΜΗ)")
@_needs_registry
def s10(df):
    profile = _profile(df)

    def changed(p, issue):
        if not (p and p.get("found")):
            return False
        dates = pd.to_datetime([d for x in p.get("persons", []) for d in (x.get("from"), x.get("to")) if d], errors="coerce")
        return bool(((issue - dates).days.to_series().between(0, 365)).any())

    fires = pd.Series([changed(p, i) for p, i in zip(profile, df["issue"])], index=df.index)
    return fires.astype(float).where(profile.notna()), fires.map({True: "an owner or director changed within 12 months before the award", False: ""})


@metric("S11", "S", "Award far above the contractor's share capital (ΓΕΜΗ)")
@_needs_registry
def s11(df):
    profile = _profile(df)
    capital = profile.map(lambda p: (p or {}).get("capital") if p and p.get("found") else np.nan).astype(float)
    ratio = df["amount"] / capital.where(capital > 0)
    cutoff = ratio.quantile(0.99)
    fires = ratio > cutoff
    score = fires.astype(float).where(capital.notna())
    score[(capital <= 1) & (df["amount"] >= 30_000)] = 0.5
    return score, ratio.where(fires).map(lambda r: f"award is {r:,.0f}× the contractor's share capital" if r == r else "")


# ── B: buyer behaviour and concentration ──────────────────────────────────────────
@metric("B1", "B", "Supplier takes a large share of the buyer's spending")
def b1(df):
    score, reason = _empty(df)
    named = df[df["afm"] != ""]
    unit_total = df.groupby("unit")["amount"].sum()
    unit_n = df.groupby("unit").size()
    share = named.groupby(["unit", "afm"])["amount"].sum() / unit_total.reindex(named.groupby(["unit", "afm"]).size().index.get_level_values(0)).values
    for (unit, afm), s in share[share > 0.4].items():
        if unit_n[unit] >= 3:
            rows = named.index[(named["unit"] == unit) & (named["afm"] == afm)]
            score[rows] = 1.0
            reason[rows] = f"supplier holds {s:.0%} of this buyer's spending"
    return score, reason


@metric("B2", "B", "Concentrated market for this buyer")
def b2(df):
    score, reason = _empty(df)
    named = df[(df["afm"] != "") & (df["cpv_div"] != "")]
    for (unit, div, year), g in named.groupby(["unit", "cpv_div", "year"]):
        if len(g) < 5:
            continue
        shares = g.groupby("afm")["amount"].sum() / max(g["amount"].sum(), 1)
        hhi = float((shares ** 2).sum())
        if hhi > 0.7:
            rows = g.index[g["afm"] == shares.idxmax()]
            score[rows] = 1.0
            reason[rows] = f"buyer's CPV {div} market has HHI {hhi:.2f}; this supplier dominates it"
    return score, reason


@metric("B3", "B", "Top-percentile direct-award volume between one buyer and one supplier")
def b3(df):
    score, reason = _empty(df)
    pairs = df[df["direct"] & (df["afm"] != "")].groupby(["unit", "afm"])["amount"].sum()
    if pairs.empty:
        return score, reason
    for (unit, afm), total in pairs[pairs >= pairs.quantile(0.99)].items():
        rows = df.index[(df["unit"] == unit) & (df["afm"] == afm) & df["direct"]]
        score[rows] = 1.0
        reason[rows] = f"{_eur(total)} in direct awards between this buyer and supplier (top 1% of pairs)"
    return score, reason


@metric("B4", "B", "Same dominant supplier retained across periods")
def b4(df):
    score, reason = _empty(df)
    middle = df["issue"].min() + (df["issue"].max() - df["issue"].min()) / 2
    named = df[(df["afm"] != "") & (df["cpv_div"] != "")].assign(half=lambda d: d["issue"] >= middle)
    for (unit, div), g in named.groupby(["unit", "cpv_div"]):
        tops = []
        for _, gh in g.groupby("half"):
            shares = gh.groupby("afm")["amount"].sum() / max(gh["amount"].sum(), 1)
            if len(gh) >= 3:
                tops.append((shares.idxmax(), shares.max()))
        if len(tops) == 2 and tops[0][0] == tops[1][0] and min(tops[0][1], tops[1][1]) >= 0.5:
            rows = g.index[g["afm"] == tops[0][0]]
            score[rows] = 0.5
            reason[rows] = f"same supplier holds over half of CPV {div} in both halves of the period"
    return score, reason


@metric("B5", "B", "Signer directs an outlying share of signed value to one supplier")
def b5(df):
    score, reason = _empty(df)
    named = df[(df["signer"] != "") & (df["afm"] != "")]
    stats = []
    for signer, g in named.groupby("signer"):
        if len(g) >= 10:
            shares = g.groupby("afm")["amount"].sum() / max(g["amount"].sum(), 1)
            stats.append((signer, shares.idxmax(), shares.max()))
    if not stats:
        return score, reason
    top = pd.DataFrame(stats, columns=["signer", "afm", "share"])
    fence = max(_upper_fence(top["share"]), 0.5)
    for _, r in top[top["share"] > fence].iterrows():
        rows = named.index[(named["signer"] == r["signer"]) & (named["afm"] == r["afm"])]
        score[rows] = 1.0
        reason[rows] = f"{r['share']:.0%} of this signer's signed value goes to this supplier"
    return score, reason


@metric("B6", "B", "Supplier depends on one buyer (within the covered ministries)")
def b6(df):
    score, reason = _empty(df)
    named = df[df["afm"] != ""]
    pair = named.groupby(["afm", "unit"])["amount"].transform("sum")
    supplier_total = named.groupby("afm")["amount"].transform("sum")
    supplier_n = named.groupby("afm")["amount"].transform("size")
    share = pair / supplier_total.clip(lower=1)
    rows = named.index[(share >= 0.8) & (supplier_n >= 3)]
    score[rows] = 0.5
    reason[rows] = [f"{s:.0%} of this supplier's covered awards come from one buyer" for s in share[rows]]
    return score, reason


@metric("B7", "B", "Sudden growth in a supplier's awards")
def b7(df):
    score, reason = _empty(df)
    middle = df["issue"].min() + (df["issue"].max() - df["issue"].min()) / 2
    named = df[df["afm"] != ""]
    first = named[named["issue"] < middle].groupby("afm")["amount"].sum()
    second = named[named["issue"] >= middle].groupby("afm")["amount"].sum()
    growth = (second / first[first >= 10_000]).dropna()
    if growth.empty:
        return score, reason
    for afm, g in growth[growth >= max(growth.quantile(0.99), 5)].items():
        rows = named.index[(named["afm"] == afm) & (named["issue"] >= middle)]
        score[rows] = 1.0
        reason[rows] = f"supplier's awards grew {g:.0f}× between the two halves of the period"
    return score, reason


@metric("B8", "B", "Supplier wins across unusually many unrelated markets")
def b8(df):
    score, reason = _empty(df)
    named = df[(df["afm"] != "") & (df["cpv_div"] != "")]
    per = named.groupby("afm").agg(n=("id", "size"), divs=("cpv_div", "nunique"))
    per = per[per["n"] >= 20]
    if per.empty:
        return score, reason
    ratio = per["divs"] / per["n"]
    fence = _upper_fence(ratio)
    for afm, r in ratio[ratio > fence].items():
        rows = named.index[named["afm"] == afm]
        score[rows] = 0.5
        reason[rows] = f"supplier wins in {per.at[afm, 'divs']} CPV divisions over {per.at[afm, 'n']} awards"
    return score, reason


# ── N: network ────────────────────────────────────────────────────────────────────
def buyer_supplier_graph(df: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    for (unit, afm), n in df[df["afm"] != ""].groupby(["unit", "afm"]).size().items():
        graph.add_edge(("buyer", unit), ("supplier", afm), weight=n)
    return graph


@metric("N1", "N", "Supplier in the innermost core of the buyer–supplier network")
def n1(df):
    score, reason = _empty(df)
    graph = buyer_supplier_graph(df)
    if graph.number_of_edges() == 0:
        return score, reason
    core = nx.core_number(graph)
    top = max(core.values())
    members = {node[1] for node, k in core.items() if k == top and node[0] == "supplier"}
    fires = df["afm"].isin(members)
    score[fires] = 0.5
    reason[fires] = f"supplier is in the network's innermost {top}-core"
    return score, reason


@metric("N2", "N", "Supplier with top-decile network centrality")
def n2(df):
    score, reason = _empty(df)
    graph = buyer_supplier_graph(df)
    if graph.number_of_edges() == 0:
        return score, reason
    # On the largest connected component: the sparse solver needs a connected graph, and power
    # iteration oscillates on bipartite graphs. Suppliers outside it count as not central.
    giant = graph.subgraph(max(nx.connected_components(graph), key=len))
    centrality = nx.eigenvector_centrality_numpy(giant, weight="weight") if giant.number_of_nodes() > 2 else {}
    suppliers = pd.Series({node[1]: abs(c) for node, c in centrality.items() if node[0] == "supplier"}, dtype=float)
    top = set(suppliers[suppliers >= suppliers.quantile(0.9)].index) if len(suppliers) else set()
    fires = df["afm"].isin(top)
    score[fires] = 0.5
    reason[fires] = "supplier is in the top decile of network centrality"
    return score, reason


@metric("N3", "N", "Contract in a network community with clustered red flags")
def n3(df):
    score, reason = _empty(df)
    graph = buyer_supplier_graph(df)
    if graph.number_of_edges() == 0:
        return score, reason
    flagged = (a2(df)[0] >= 1) | (p5(df)[0] >= 1) | (a3(df)[0] >= 1)
    community_of = {}
    for i, nodes in enumerate(nx.community.louvain_communities(graph, weight="weight", seed=0)):
        for node in nodes:
            community_of[node] = i
    community = df["afm"].map(lambda a: community_of.get(("supplier", a)))
    base = flagged.mean()
    rate = flagged.groupby(community).agg(["mean", "size"])
    risky = rate[(rate["size"] >= 10) & (rate["mean"] >= 2 * base)].index
    fires = community.isin(risky)
    score[fires] = 0.5
    reason[fires] = "network community with at least twice the average rate of threshold and repeat-award flags"
    return score, reason


def _person_and_address_links(df: pd.DataFrame) -> Dict[str, set]:
    """ΑΦΜ -> set of keys (person names, address) from ΓΕΜΗ profiles, for linking firms."""
    keys = {}
    for profiles in df["profiles"].dropna():
        for afm, p in profiles.items():
            if p.get("found"):
                keys[afm] = {("person", normalize(x["name"])) for x in p.get("persons", []) if x.get("name")}
                if p.get("address"):
                    keys[afm].add(("address", p["address"]))
    return keys


@metric("N4", "N", "Co-winners linked by a shared owner, director or address (ΓΕΜΗ)")
@_needs_registry
def n4(df):
    score, reason = _empty(df)
    links = _person_and_address_links(df)
    for (unit, div), g in df[(df["afm"] != "") & (df["cpv_div"] != "")].groupby(["unit", "cpv_div"]):
        afms = [a for a in g["afm"].unique() if a in links]
        for i, a in enumerate(afms):
            for b in afms[i + 1:]:
                shared = links[a] & links[b]
                if shared:
                    rows = g.index[g["afm"].isin([a, b])]
                    score[rows] = 1.0
                    reason[rows] = f"co-winning suppliers share a {next(iter(shared))[0]} in ΓΕΜΗ"
    return score, reason


@metric("N5", "N", "Project split across linked firms (ΓΕΜΗ)")
@_needs_registry
def n5(df):
    score, reason = _empty(df)
    links = _person_and_address_links(df)
    candidates = df[(df["afm"] != "") & (df["amount"] > 0) & (df["amount"] <= df["ceiling_gross"])].sort_values("issue")
    for unit, g in candidates.groupby("unit"):
        rows = list(g.itertuples())
        for i, first in enumerate(rows):
            linked = [r.Index for r in rows[i + 1:] if r.afm != first.afm and (r.issue - first.issue).days <= 90
                      and links.get(first.afm, set()) & links.get(r.afm, set())
                      and _similar(df.loc[first.Index], df.loc[r.Index])]
            members = [first.Index] + linked
            if len(members) >= 2 and df.loc[members, "amount"].sum() > df.loc[members, "ceiling_gross"].max():
                score[members] = 1.0
                reason[members] = "same-object sub-threshold awards to linked firms exceed the ceiling together"
    return score, reason


@metric("N6", "N", "One person behind several winning firms (ΓΕΜΗ)")
@_needs_registry
def n6(df):
    score, reason = _empty(df)
    links = _person_and_address_links(df)
    firms_of = {}
    for afm, keys in links.items():
        for kind, key in keys:
            if kind == "person":
                firms_of.setdefault(key, set()).add(afm)
    for person, firms in firms_of.items():
        if len(firms) >= 3:
            rows = df.index[df["afm"].isin(firms)]
            score[rows] = 1.0
            reason[rows] = f"a person in ΓΕΜΗ is linked to {len(firms)} winning firms"
    return score, reason


@metric("N7", "N", "Many winning firms at one address (ΓΕΜΗ)")
@_needs_registry
def n7(df):
    score, reason = _empty(df)
    links = _person_and_address_links(df)
    firms_at = {}
    for afm, keys in links.items():
        for kind, key in keys:
            if kind == "address":
                firms_at.setdefault(key, set()).add(afm)
    for address, firms in firms_at.items():
        if len(firms) >= 5:
            rows = df.index[df["afm"].isin(firms)]
            score[rows] = 1.0
            reason[rows] = f"{len(firms)} winning firms share one registered address"
    return score, reason


@metric("N8", "N", "Signing official's name matches a person of the contractor (ΓΕΜΗ)")
@_needs_registry
def n8(df):
    if "signer_name" not in df:
        return _empty(df, np.nan)
    links = _person_and_address_links(df)
    fires = pd.Series([bool(s) and ("person", normalize(s)) in links.get(a, set()) for s, a in zip(df["signer_name"], df["afm"])], index=df.index)
    return fires.astype(float), fires.map({True: "the signing official's name appears among the contractor's persons in ΓΕΜΗ", False: ""})


# ── G: transparency and data quality ──────────────────────────────────────────────
@metric("G1", "G", "Large award without a named contractor")
def g1(df):
    fires = (df["afm"] == "") & (df["amount"] >= df["ceiling_gross"])
    return fires.astype(float), fires.map({True: "award above the direct-award ceiling with no contractor listed", False: ""})


@metric("G2", "G", "Award from €2,500 without a ΚΗΜΔΗΣ id")
def g2(df):
    fires = (df["adam"] == "") & (df["amount"] >= KIMDIS_MIN)
    return fires.astype(float), fires.map({True: "award of €2,500 or more without a ΚΗΜΔΗΣ (ΑΔΑΜ) id", False: ""})


@metric("G3", "G", "Buyer with incomplete decision records", buyer_level=True)
def g3(df):
    complete = pd.DataFrame({"afm": df["afm"] != "", "cpv": df["cpv"] != "", "amount": df["amount"] > 0, "adam": df["adam"] != ""}).mean(axis=1)
    by_unit = complete.groupby(df["unit"]).mean()[df.groupby("unit").size() >= 10]
    score, reason = _empty(df, np.nan)
    if by_unit.empty:
        return score, reason
    q1, q3 = by_unit.quantile([0.25, 0.75])
    lower_fence = q1 - 1.5 * (q3 - q1)
    for unit, c in by_unit.items():
        rows = df.index[df["unit"] == unit]
        score[rows] = float(c < lower_fence)
        reason[rows] = f"buyer's records are {c:.0%} complete" if c < lower_fence else ""
    return score, reason


@metric("G4", "G", "Buyer corrects decisions unusually often", buyer_level=True)
def g4(df):
    share = df["corrected"].groupby(df["unit"]).mean()[df.groupby("unit").size() >= 10]
    score, reason = _empty(df, np.nan)
    if share.empty:
        return score, reason
    fence = _upper_fence(share)
    for unit, s in share.items():
        rows = df.index[df["unit"] == unit]
        score[rows] = float(s > fence)
        reason[rows] = f"{s:.0%} of the buyer's decisions are corrected versions" if s > fence else ""
    return score, reason


# ── C: collusion proxies without bids ─────────────────────────────────────────────
@metric("C1", "C", "Turn-taking among a stable set of winners")
def c1(df):
    score, reason = _empty(df)
    rng = np.random.default_rng(0)
    for (unit, grp), g in df[(df["afm"] != "") & (df["cpv_grp"] != "")].sort_values("issue").groupby(["unit", "cpv_grp"]):
        winners = g["afm"].tolist()
        if len(winners) < 8 or not 3 <= len(set(winners)) <= 6:
            continue
        switches = np.mean([a != b for a, b in zip(winners, winners[1:])])
        null = [np.mean([a != b for a, b in zip(p, p[1:])]) for p in (rng.permutation(winners) for _ in range(200))]
        top_share = pd.Series(winners).value_counts(normalize=True).iloc[0]
        if switches >= 0.9 and switches > np.quantile(null, 0.95) and top_share <= 0.5:
            score[g.index] = 0.5
            reason[g.index] = f"{len(set(winners))} suppliers take turns winning CPV {grp} from this buyer"
    return score, reason


@metric("C4", "C", "Unsupervised anomaly (isolation forest)")
def c4(df):
    score, reason = _empty(df)
    usable = df["amount"] > 0
    if usable.sum() < 100:
        return score, reason
    share = df.groupby(["unit", "afm"])["amount"].transform("sum") / df.groupby("unit")["amount"].transform("sum")
    repeat = df.groupby(["unit", "afm"])["id"].transform("size").where(df["afm"] != "", 0)
    features = pd.DataFrame({
        "log_amount": np.log(df["amount"].clip(lower=1)),
        "to_ceiling": df["amount"] / df["ceiling_gross"],
        "share": share.where(df["afm"] != "", 0).fillna(0),
        "repeat": repeat,
        "direct": df["direct"].astype(float),
    })[usable]
    model = IsolationForest(n_estimators=200, contamination=0.01, random_state=0).fit(features)
    outlier = pd.Series(model.predict(features) == -1, index=features.index)
    rows = outlier.index[outlier]
    score[rows] = 1.0
    reason[rows] = "unusual combination of amount, threshold distance, supplier share and repeat awards"
    return score, reason


@metric("C2", "C", "Market partition: suppliers each confined to a different buyer")
def c2(df):
    score, reason = _empty(df)
    named = df[(df["afm"] != "") & (df["cpv_grp"] != "")]
    for grp, g in named.groupby("cpv_grp"):
        counts = g.groupby("afm").agg(n=("id", "size"), units=("unit", "nunique"), home=("unit", lambda u: u.mode().iloc[0]))
        regular = counts[counts["n"] >= 3]
        if len(regular) >= 3 and (regular["units"] == 1).all() and regular["home"].nunique() == len(regular):
            rows = g.index[g["afm"].isin(regular.index)]
            score[rows] = 0.5
            reason[rows] = f"{len(regular)} regular suppliers of CPV {grp} each serve a different buyer exclusively"
    return score, reason


@metric("C3", "C", "Related winners in one market (ΓΕΜΗ)")
def c3(df):
    return n4(df)


# ── composite ─────────────────────────────────────────────────────────────────────
def score_contracts(df: pd.DataFrame, metric_ids: Optional[List[str]] = None) -> pd.DataFrame:
    """Per contract: each metric's score and reason, the unweighted composite (mean of the
    contract-level scores that apply) and the number of themes with a firing metric."""
    selected = [METRICS[m] for m in (metric_ids or METRICS)]
    if {"A3", "A3c", "N3"} & {m.id for m in selected}:
        df = df.join(splitting_clusters(df))
    out = pd.DataFrame(index=df.index)
    reasons = pd.DataFrame(index=df.index)
    for m in selected:
        out[m.id], reasons[m.id] = m.fn(df)
    contract_level = [m for m in selected if not m.buyer_level]
    out["composite"] = out[[m.id for m in contract_level]].mean(axis=1, skipna=True)
    fired_themes = pd.DataFrame({theme: out[[m.id for m in contract_level if m.theme == theme]].ge(1).any(axis=1)
                                 for theme in sorted({m.theme for m in contract_level})})
    out["themes"] = fired_themes.sum(axis=1)
    ids = [m.id for m in contract_level]
    fired = out[ids].ge(0.5).to_numpy()   # weak signals are listed too; themes count only firing ones
    texts = reasons[ids].to_numpy()
    out["flags"] = [", ".join(m for m, f in zip(ids, row) if f) for row in fired]
    out["reasons"] = ["; ".join(f"{m}: {t}" for m, f, t in zip(ids, row, text) if f and t) for row, text in zip(fired, texts)]
    return out
