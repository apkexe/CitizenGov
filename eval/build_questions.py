"""
Generate the chat evaluation questions and reference answers from the cached contracts.

Usage:
    python eval/build_questions.py [eval/questions.csv]
"""
import csv
import gzip
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.risk.features import build_frame
from app.text_utils import normalize

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "audited_contracts_cache.json.gz")

EXPLANATORY = [
    ("Εξήγησε γιατί μια σύμβαση με άγνωστο ανάδοχο και υψηλό ποσό είναι ύποπτη.",
     "Χωρίς αναγνωρισμένο ανάδοχο δεν μπορεί να ελεγχθεί η αξιοπιστία, η εμπειρία και οι πιθανές συγκρούσεις συμφερόντων. Σε συνδυασμό με υψηλό ποσό αυξάνεται ο κίνδυνος κατασπατάλησης ή απάτης."),
    ("Εξήγησε γιατί ο μεγάλος προϋπολογισμός δεν σημαίνει αυτόματα υψηλό κίνδυνο.",
     "Μεγάλοι προϋπολογισμοί μπορεί να είναι δικαιολογημένοι για εθνικής κλίμακας έργα. Ο κίνδυνος αυξάνεται μόνο σε συνδυασμό με ασαφή περιγραφή, άγνωστο ανάδοχο, απευθείας ανάθεση ή κατάτμηση."),
    ("Τι είναι η κατάτμηση σύμβασης και πώς την εντοπίζει το CitizenGov;",
     "Κατάτμηση είναι το σπάσιμο ενός μεγαλύτερου έργου σε μικρότερες αναθέσεις κάτω από το όριο απευθείας ανάθεσης (30.000 € χωρίς ΦΠΑ, 37.200 € με ΦΠΑ), ώστε να αποφευχθεί ο διαγωνισμός. Το CitizenGov επισημαίνει αναθέσεις του ίδιου φορέα στον ίδιο ανάδοχο για το ίδιο αντικείμενο μέσα σε 90 ημέρες, που η καθεμία είναι κάτω από το όριο αλλά μαζί το ξεπερνούν."),
    ("Τι συστάσεις θα έκανες για τη βελτίωση της διαφάνειας στις δημόσιες αποφάσεις;",
     "Υποχρεωτική καταγραφή αναδόχου, αναλυτική περιγραφή αντικειμένου, τεκμηρίωση του ποσού, δημόσιες τιμές αναφοράς, ανεξάρτητος έλεγχος για ποσά άνω ορίου και καταγραφή του αριθμού προσφορών."),
]


def eur(x: float) -> str:
    return "€" + f"{x:,.0f}".replace(",", ".")


def of(ministry: str) -> str:
    """Genitive for "του …": the ministry names are nominative ("Υπουργείο Εσωτερικών")."""
    return "του " + ministry.replace("Υπουργείο ", "Υπουργείου ", 1)


def short(ministry: str) -> str:
    return ministry.replace("Υπουργείο ", "Υπ. ")


def describe(c: dict) -> str:
    return f"{c['id']} ({eur(c['budget'])}, {c['contractor']})"


def build(contracts: list) -> list:
    rows = []
    high = [c for c in contracts if c.get("risk_level") == "High"]
    by_ministry = Counter(c["organization"] for c in high)

    if high:
        parts = ", ".join(f"{n} στο {short(m)}" for m, n in by_ministry.most_common())
        rows.append(("Πόσες συμβάσεις υψηλού κινδύνου υπάρχουν και σε ποια υπουργεία;",
                     f"Υπάρχουν {len(high)} συμβάσεις υψηλού κινδύνου: {parts}."))
        top_ministry = by_ministry.most_common(1)[0][0]
        top = sorted((c for c in high if c["organization"] == top_ministry), key=lambda c: -c["budget"])
        rows.append((f"Ποιες συμβάσεις {of(top_ministry)} έχουν υψηλό κίνδυνο;",
                     f"{len(top)} συμβάσεις υψηλού κινδύνου. Οι μεγαλύτερες: " + "; ".join(describe(c) for c in top[:3]) + "."))
        largest = max(high, key=lambda c: c["budget"])
        rows.append((f"Τι ρίσκο έχει η σύμβαση {largest['id']};",
                     f"Υψηλού κινδύνου (High), {largest['organization']}, {eur(largest['budget'])}, ανάδοχος {largest['contractor']}. "
                     f"Αιτιολόγηση: {largest.get('risk_summary', '')[:300]}"))

    ministries = Counter(c["organization"] for c in contracts)
    calm = [m for m in ministries if m not in by_ministry]
    if calm:
        m = min(calm, key=lambda x: ministries[x])
        medium = sum(1 for c in contracts if c["organization"] == m and c.get("risk_level") == "Medium")
        rows.append((f"Ποια σύμβαση υψηλού κινδύνου υπάρχει στο {m};",
                     f"Δεν υπάρχει σύμβαση υψηλού κινδύνου στο {m}. Υπάρχουν {medium} μεσαίου κινδύνου."))

    split = [c for c in contracts if "A3c" in (c.get("risk_flags") or "")]
    if split:
        m, n = Counter(c["organization"] for c in split).most_common(1)[0]
        vendors = Counter(c["contractor"] for c in split if c["organization"] == m).most_common(3)
        rows.append((f"Βρες πιθανές κατατμήσεις συμβάσεων στο {m}.",
                     f"{n} αναθέσεις επισημαίνονται ως πιθανή κατάτμηση κοντά στο όριο. Κυριότεροι ανάδοχοι: "
                     + ", ".join(f"{v} ({k} αναθέσεις)" for v, k in vendors) + "."))

    no_tender = build_frame(contracts).set_index("id")["direct"]
    for m in sorted(ministries, key=lambda x: ministries[x])[2:4]:
        # by ΑΦΜ: one company is often spelled several ways
        awarded = [c for c in contracts if c["organization"] == m and c["contractor_afm"] and no_tender[c["id"]]]
        direct = Counter(c["contractor_afm"] for c in awarded)
        name = {c["contractor_afm"]: c["contractor"] for c in awarded}
        rows.append((f"Ποιοι ανάδοχοι πήραν τις περισσότερες αναθέσεις χωρίς διαγωνισμό από το {m};",
                     "; ".join(f"{name[a]} (ΑΦΜ {a}): {k} αναθέσεις" for a, k in direct.most_common(3)) + "."))
        largest = max((c for c in contracts if c["organization"] == m), key=lambda c: c["budget"])
        rows.append((f"Ποια είναι η μεγαλύτερη σύμβαση {of(m)};", f"Η {describe(largest)}: {largest['description'][:200]}"))

    m = ministries.most_common(1)[0][0]
    big = sorted((c for c in contracts if c["organization"] == m and c["budget"] > 1_000_000), key=lambda c: -c["budget"])
    rows.append((f"Ποιες συμβάσεις {of(m)} ξεπερνούν το 1.000.000 ευρώ;",
                 f"{len(big)} συμβάσεις. Οι μεγαλύτερες: " + "; ".join(describe(c) for c in big[:3]) + "."))

    fuel = [c for c in contracts if "καυσιμ" in normalize(c["description"])]
    rows.append(("Πόσες αναθέσεις αφορούν καύσιμα και ποιο είναι το συνολικό τους ποσό;",
                 f"{len(fuel)} αναθέσεις (θέμα με «καύσιμ-»), συνολικά {eur(sum(c['budget'] for c in fuel))}."))

    m = sorted(ministries, key=lambda x: ministries[x])[-3]
    cleaning = sorted((c for c in contracts if c["organization"] == m and "καθαρισ" in normalize(c["description"])),
                      key=lambda c: -c["budget"])
    rows.append((f"Βρες αναθέσεις για καθαρισμό {of(m)}.",
                 f"{len(cleaning)} αναθέσεις με «καθαρισ-» στο θέμα, π.χ. "
                 + "; ".join(f"{describe(c)}: {c['description'][:80]}" for c in cleaning[:3]) + "."))

    m = ministries.most_common(1)[0][0]
    signed, amount, position = Counter(), Counter(), {}
    for c in contracts:
        if c["organization"] == m:
            for signer in json.loads(c["signers"]):
                name = f"{signer['last']} {signer['first']}"
                signed[name] += 1
                amount[name] += c["budget"]
                position[name] = signer["position"]
    name, n = signed.most_common(1)[0]
    rows.append((f"Ποιος υπέγραψε τις περισσότερες αναθέσεις {of(m)};",
                 f"{name} ({position[name]}): {n} αναθέσεις, συνολικά {eur(amount[name])}."))
    return rows + EXPLANATORY


def main(out_path: str):
    with gzip.open(CACHE, "rt", encoding="utf-8") as f:
        contracts = [c for c in json.load(f) if c.get("status") != "REVOKED"]
    rows = build(contracts)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "expected_answer"])
        writer.writerows(rows)
    print(f"{len(rows)} questions from {len(contracts)} contracts -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "questions.csv"))
