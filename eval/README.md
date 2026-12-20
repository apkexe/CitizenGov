# Evaluating CitizenGov

The evaluations:

- **Chat answers** (`evaluate_chat.py`, `build_questions.py`, `questions.csv`, `results.csv`): see the main README.
- **Risk metrics** (`app/risk`): how precisely each red-flag metric points at contracts that
  deserve scrutiny.
- **Name matches** (`evaluate_relations.py`): whether official–vendor name matches beat chance.

## Why two kinds of precision

No dataset of confirmed procurement fraud exists for Greece, so precision is measured two ways:

1. **Against real labels, abroad.** Medina-Hernández, Kertész & Fazekas (*Scientific Reports* 16,
   22382, 2026) published 2.3 million Mexican federal contracts (CompraNet, 2011–2022) labelled with
   suppliers that the Mexican state sanctioned: SFP sanctions and the SAT list of shell companies
   issuing fake invoices (EFOS). Their data: <https://github.com/mmedina-hdez/detecting_corruption_mexico>.
   Precision = share of flagged contracts that went to a sanctioned supplier; lift = precision / base rate.
   The labels are positive-unlabelled: an unsanctioned supplier is not proven clean, so precision is
   a lower bound.
2. **Against an expert-judgment proxy, in Greece.** For a sample of contracts flagged by each metric,
   the configured LLM sees the contract and the same buyer's other awards to the same supplier and
   rates how much a procurement auditor would want to examine it (1–5), **without being shown the
   flag**. The same is done for random contracts (the baseline) and for the old rule's flags. A
   separate pass, with the flag shown, checks whether the flagged pattern is really there
   (detector precision).

Metric selection uses only the Mexican years 2011–2016; the reported Mexican numbers come from
2017–2022, which the selection never saw.

## Adapting the metrics to Mexico

The Mexican data has no CPV codes, titles, signers or ΚΗΜΔΗΣ ids. `benchmark_mexico.py` maps:

| CitizenGov | Mexico |
|---|---|
| buyer (unit) | `purchasing_unit_id` |
| supplier ΑΦΜ | `RFC`, or the cleaned supplier name when the RFC is missing (36%) |
| market (CPV) | supply type: goods / services / works |
| procedure | `procedure_type_fixed` (direct, direct after a failed tender, restricted, open) |
| direct-award ceiling (€30,000 net / €37,200 gross) | per buyer-year, the 99th percentile of its Art. 42 (amount-based) direct awards |
| ΓΕΜΗ founding date | incorporation date encoded in a company's 12-character RFC |
| elections / changes of government | Mexican federal dates |

Metrics that need data Mexico does not publish (subject text, signers, publication time, ΚΗΜΔΗΣ,
Greek ΑΦΜ check digit, decision links, ΓΕΜΗ persons and addresses) are not benchmarked there.

## Reproducing

```bash
# Greek data: one year of Δ.1 decisions for the 7 ministries (~19,000)
python eval/fetch_diavgeia_period.py 2025-12-01 2026-11-30 data/d1_year.jsonl
# Greek precision check (needs LLM credentials; ~1,500 short LLM calls)
python eval/evaluate_metrics_greek.py data/d1_year.jsonl out/greek
python eval/evaluate_metrics_greek.py data/d1_year.jsonl out/greek --blind
# Mexican benchmark: download data.zip from the repository above and extract
# data/processed_data/{mxc11to22_base,contracts2ml}.feather
python eval/benchmark_mexico.py <processed_data_dir> out/mexico
python eval/analyze_mexico.py out/mexico/mexico_scores.parquet <processed_data_dir> out/mexico
```

Never load the `.pickle` files from that archive: unpickling runs code.

## Results (December 2026)

### Mexico: real labels, held-out years 2017–2022

1,192,134 contracts; 3.94% went to a sanctioned supplier (base rate). Precision of the contracts
each rule flags, with 95% Wilson intervals:

| Flag | Contracts flagged | Precision (95% CI) | Lift |
|---|---|---|---|
| **N1 and C4**: core supplier, isolation-forest anomaly (**the app's supplier gate**, chosen on 2011–2016) | 0.09% | **47.5% (44.3–50.8)** | **12.1×** |
| N1 and (A5 or C4) | 0.12% | 41.6% (38.8–44.5) | 10.5× |
| N1: supplier in the network's innermost core | 11.2% | 21.0% (20.8–21.2) | 5.3× |
| A5: robust size outlier | 0.9% | 8.8% | 2.2× |
| C4: isolation-forest anomaly | 1.0% | 7.2% | 1.8× |
| Old rule: amount > 3× category mean | 3.2% | 6.4% | 1.6× |
| Paper's CRI (red-flag average), top 1% | 1.0% | 4.7% | 1.2× |
| A3: splitting | 23.8% | 5.1% | 1.3× |
| A3c: splitting at the ceiling | 3.6% | 1.1% | 0.3× |
| S1/S2: young company (founding date from the RFC) | 0.8% / 0.1% | 2.6% / 3.3% | 0.7× / 0.8× |
| All metrics summed with equal weight, top 1% | 1.0% | 0.2% | 0.05× |

Checks on that result:

- **Choosing without peeking.** The supplier gate is the most precise of 31 candidate gates on the
  selection years (among gates flagging at least 0.05% of contracts); the test years were not used
  to choose it. (`gates.csv`)
- **Suppliers seen before.** The most precise gates owe their precision to suppliers that keep winning
  across periods: on suppliers never seen in 2011–2016 they flag about 18 contracts, none sanctioned,
  too few to judge. N1 itself generalises: 8.5% precision on unseen suppliers, 5.5× the base rate.
- **Is "network core" just "big supplier"?** At the same coverage as N1 (11.2%), the suppliers with
  most contracts reach 14.0% precision against N1's 21.0%. Among those big suppliers, the ones in the
  core reach 29.0%, the rest 1.0%. (`size_baseline.csv`)
- Adding every metric destroys precision; forward selection picked N1, then P5, which did not
  generalise. Splitting and company age do not predict *sanctioned suppliers*: the labels are about
  the supplier, not about how a contract was awarded.

Full tables: `metric_precision.csv`, `gates.csv`, `size_baseline.csv`, `rankings.csv`,
`forward_selection.csv` in the output folder.

### Greece: expert-judgment proxy, one year of Δ.1 decisions (18,844 contracts)

Share of sampled contracts rated 4–5 ("an auditor should examine this"), judged **without** seeing
the flag; 25–30 contracts per row, so only large gaps are reliable (a 95% interval is about ±18 points
at 50%, ±8 points at 5%).

| Sample | Rated 4–5 |
|---|---|
| Random contracts | 3% |
| Old 3× rule | 18% |
| **A3c: project split at the ceiling (the app's splitting gate)** | **48%** |
| A3: splitting | 24% |
| B7: sudden growth of a supplier | 24% |
| A5, B3, P6 | 16% |
| N1 (network core) | 10% |
| A5 or C4 | 7% |
| Most other metrics | 0–12% |

Detector precision (the judge, shown the flag, confirms the pattern is really there): A3c 64%,
A3 60%, A1 96%, A2 88%, P5 92%, A4 88%, G2 96%, S12 8%. The judge sees one buyer's history with one
supplier, so network signals (N1) are invisible to it: a weak test for them, a fair one for splitting.

Judge reliability: 60 contracts judged twice gave the same score 78% of the time and never differed
by more than one point; the "worth examining" call agreed in 93% (Cohen's κ 0.71, Spearman 0.85).

Procedure classifier (P1) against LLM-read labels of 200 subjects: direct award precision 70/70
(100%), recall 70/73 (96%); competitive 9/9. Δ.2.2 decisions are competitive by type.

### What the app uses

`app/risk/__init__.py`: a contract goes to the AI audit when either gate fires:
- **supplier risk**: N1 and C4, the most precise gate on real labels, chosen without the test years;
- **splitting at the ceiling**: A3c, for a project cut into €30,000-net / €37,200-gross pieces for one
  vendor; the most precise for splitting in Greek data (a breach of procedure, which the Mexican
  supplier labels do not measure).

All 59 metrics stay available in `app/risk/metrics.py`; the ΓΕΜΗ metrics return "not applicable"
for contracts whose contractors have no stored ΓΕΜΗ profile yet.

### Officials and vendors with the same name (December 2026)

`python eval/evaluate_relations.py <leads_dir>`: how often the signing official's name appears in the
vendor's name, and among the vendor's ΓΕΜΗ owners and board members (one person at a time), against
chance. Chance is measured by shuffling which official signed which award, 200 times, within the
ministry and within the issuing unit (which keeps local officials with local vendors).

| Awards with a match | In the vendor's name | Among the vendor's ΓΕΜΗ persons |
|---|---|---|
| Signed awards compared | 23,999 | 15,360 (vendors with persons listed) |
| Real pairs | 0.138% (6 pairs) | 0.137% (8 person matches) |
| Officials shuffled within the ministry | 0.031%: real is 4.5x | 0.091%: real is 1.5x |
| Officials shuffled within the issuing unit | 0.143%: real is 1.0x | 0.163%: real is 0.8x |

No official shares a full name with a vendor or with any of 10,348 ΓΕΜΗ owners and board members of
5,497 registered vendors; every match is a shared surname, plus one person whose father bears the
official's full name (ΓΕΜΗ writes persons as surname, first name(s), father's name). None involves the
political leadership. The rates beat chance across a ministry but not within an issuing unit:
surnames cluster by region, and local officials sign for local vendors. So the data shows no
relationship signal beyond geography; each of the 14 matches is a lead to check by hand (6 of the 8
ΓΕΜΗ persons held their role during the pair's awards). The leads files name real people: keep them
outside the repository.
