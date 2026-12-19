from datetime import date, timedelta

import pandas as pd
import streamlit as st

from app import config, relations
from app.dashboard.theme import apply_theme
from app.data_ingestion.embeddings import VectorStore
from app.data_ingestion.gemi import company_profile
from app.data_ingestion.scraper import DECISION_PAGE, fetch_pair_decisions
from app.data_ingestion.signers import POLITICAL_POSITIONS
from app.prompts.templates import format_date
from app.text_utils import normalize

TABLE_ROWS = 1_000
LINK = st.column_config.LinkColumn("Διαύγεια", display_text="Άνοιγμα")

st.set_page_config(page_title="Σχέσεις | CitizenGov", page_icon="🏛️", layout="wide")
apply_theme("Σχέσεις Αναδόχων και Υπογραφόντων",
            "Ποιος υπέγραψε τις αναθέσεις κάθε αναδόχου &mdash; και αν το όνομά του εμφανίζεται στον ανάδοχο")


@st.cache_data(ttl=600)
def load():
    contracts = VectorStore().list_contracts()
    awards = relations.signed_awards(contracts)
    return awards, relations.vendor_signer_pairs(awards), relations.company_profiles(contracts), len(contracts)


@st.cache_data(ttl=3600)
def search_diavgeia(signer_id: str, afm: str, years: int) -> pd.DataFrame:
    decisions = fetch_pair_decisions(signer_id, afm, date.today() - timedelta(days=365 * years), date.today())
    return relations.pair_decisions(decisions, afm)


def contains(column: pd.Series, text: str) -> pd.Series:
    return column.map(normalize).str.contains(normalize(text.strip()), regex=False)


awards, pairs, profiles, total = load()
st.caption(f"{awards['id'].nunique():,} από τις {total:,} αναθέσεις της βάσης ονομάζουν ανάδοχο με ΑΦΜ "
           "και μπορούν να συνδεθούν με τον υπογράφοντα.".replace(",", "."))
st.info("Οι ταυτίσεις ονομάτων είναι **ενδείξεις για έλεγχο, όχι ευρήματα**: τα επώνυμα επαναλαμβάνονται "
        "και κανένα δημόσιο μητρώο δεν καταγράφει συγγένειες. Η Διαύγεια δίνει μόνο τη σημερινή θέση κάθε υπογράφοντος.")

positions = sorted({p for ps in pairs["position"] for p in ps.split(" · ")})
col1, col2, col3 = st.columns([3, 3, 1])
chosen_positions = col1.multiselect("Θέση υπογράφοντος", positions,
                                    default=[p for p in POLITICAL_POSITIONS if p in positions])
ministries = col2.multiselect("Υπουργείο", sorted(pairs["organization"].unique()))
only_matches = col3.checkbox("Μόνο ταυτίσεις ονόματος")
col1, col2 = st.columns(2)
vendor_text = col1.text_input("Ανάδοχος ή ΑΦΜ")
signer_text = col2.text_input("Υπογράφων")

shown = pairs
if chosen_positions:
    shown = shown[shown["position"].map(lambda p: any(x in chosen_positions for x in p.split(" · ")))]
if ministries:
    shown = shown[shown["organization"].isin(ministries)]
if only_matches:
    shown = shown[shown["name_match"] != ""]
if vendor_text:
    shown = shown[contains(shown["vendor"], vendor_text) | shown["afm"].str.contains(vendor_text.strip(), regex=False)]
if signer_text:
    shown = shown[contains(shown["signer"], signer_text)]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Ζεύγη", f"{len(shown):,}".replace(",", "."))
col2.metric("Υπογράφοντες", f"{shown['signer_id'].nunique():,}".replace(",", "."))
col3.metric("Ανάδοχοι", f"{shown['afm'].nunique():,}".replace(",", "."))
col4.metric("Ταυτίσεις ονόματος", f"{(shown['name_match'] != '').sum():,}".replace(",", "."))

table = shown.head(TABLE_ROWS).reset_index(drop=True)
if len(shown) > TABLE_ROWS:
    st.caption(f"Εμφανίζονται τα {TABLE_ROWS:,} ζεύγη με τη μεγαλύτερη συνολική αξία.".replace(",", "."))
event = st.dataframe(
    table.assign(since=table["since"].map(format_date), until=table["until"].map(format_date),
                 share_of_signer=100 * table["share_of_signer"], share_of_vendor=100 * table["share_of_vendor"])[
        ["signer", "position", "vendor", "afm", "awards", "total", "share_of_signer", "share_of_vendor",
         "name_match", "since", "until", "organization"]],
    column_config={
        "signer": "Υπογράφων", "position": "Θέση", "vendor": "Ανάδοχος", "afm": "ΑΦΜ", "awards": "Αναθέσεις",
        "total": st.column_config.NumberColumn("Σύνολο", format="€ %.0f"),
        "share_of_signer": st.column_config.ProgressColumn(
            "% αναθέσεων υπογράφοντος", format="%.0f%%", min_value=0, max_value=100,
            help="Τι μέρος των αναθέσεων του υπογράφοντος πήγε σε αυτόν τον ανάδοχο"),
        "share_of_vendor": st.column_config.ProgressColumn(
            "% αναθέσεων αναδόχου", format="%.0f%%", min_value=0, max_value=100,
            help="Τι μέρος των αναθέσεων του αναδόχου υπέγραψε αυτός ο υπογράφων"),
        "name_match": "Ταύτιση ονόματος", "since": "Πρώτη", "until": "Τελευταία", "organization": "Υπουργείο",
    },
    hide_index=True, width="stretch", height=420, on_select="rerun", selection_mode="single-row",
)
if not event.selection.rows:
    st.caption("Επιλέξτε ένα ζεύγος για τις αποφάσεις του, την αναζήτηση στη Διαύγεια και τον έλεγχο στο ΓΕΜΗ.")
    st.stop()

pair = table.iloc[event.selection.rows[0]]
st.markdown(f"### {pair['signer']} → {pair['vendor']}")
st.caption(f"{pair['position']}, {pair['organization']} · ΑΦΜ αναδόχου {pair['afm']}")
signer_vendors = pairs.loc[pairs["signer_id"] == pair["signer_id"], "afm"].nunique()
col1, col2, col3, col4 = st.columns(4)
col1.metric("Αναθέσεις", int(pair["awards"]))
col2.metric("Σύνολο", f"€{pair['total']:,.0f}".replace(",", "."))
col3.metric("Του υπογράφοντος", f"{100 * pair['share_of_signer']:.0f}%",
            help=f"Ο υπογράφων έχει αναθέσεις σε {signer_vendors} αναδόχους στη βάση")
col4.metric("Του αναδόχου", f"{100 * pair['share_of_vendor']:.0f}%")
if pair["name_match"]:
    st.warning(f"**{pair['name_match']}**: το όνομα του υπογράφοντος εμφανίζεται στην επωνυμία του αναδόχου.")

stored_tab, diavgeia_tab, gemi_tab = st.tabs(["Αναθέσεις στη βάση", "Όλες οι πράξεις στη Διαύγεια", "ΓΕΜΗ"])

with stored_tab:
    stored = awards[(awards["signer_id"] == pair["signer_id"]) & (awards["afm"] == pair["afm"])].sort_values("date", ascending=False)
    st.dataframe(
        stored.assign(date=stored["date"].map(format_date), link=stored["id"].map(lambda a: DECISION_PAGE.format(ada=a)))[
            ["id", "date", "description", "budget", "decision_type", "risk_level", "link"]],
        column_config={"id": "ΑΔΑ", "date": "Ημερομηνία", "description": "Αντικείμενο",
                       "budget": st.column_config.NumberColumn("Ποσό", format="€ %.0f"),
                       "decision_type": "Τύπος", "risk_level": "Κίνδυνος", "link": LINK},
        hide_index=True, width="stretch",
    )

with diavgeia_tab:
    st.caption("Κάθε πράξη (αναθέσεις, αναλήψεις υποχρέωσης, πληρωμές, …) που υπέγραψε ο υπογράφων "
               "και ονομάζει τον ανάδοχο ως αποδέκτη, και όσες δεν είναι στη βάση.")
    years = st.slider("Έτη πίσω", 1, 15, 5)
    if st.button("Αναζήτηση στη Διαύγεια", type="primary"):
        with st.spinner("Αναζήτηση στη Διαύγεια…"):
            found = search_diavgeia(pair["signer_id"], pair["afm"], years)
        st.markdown(f"**{len(found)} πράξεις**, με ποσά συνολικά €{found['amount'].sum():,.0f}".replace(",", "."))
        st.dataframe(found.assign(date=found["date"].map(format_date)),
                     column_config={"id": "ΑΔΑ", "date": "Ημερομηνία", "type": "Είδος πράξης",
                                    "subject": "Θέμα", "amount": st.column_config.NumberColumn("Ποσό", format="€ %.0f"),
                                    "link": LINK},
                     hide_index=True, width="stretch")

with gemi_tab:
    if not config.GEMI_API_KEY:
        st.info("Για τον έλεγχο μετόχων και μελών ΔΣ του αναδόχου ορίστε το GEMI_API_KEY στο .env.")
        st.stop()
    profile = profiles.get(pair["afm"]) or company_profile(pair["afm"])   # stored, or looked up now
    if not profile["found"]:
        st.info("Ο ΑΦΜ δεν αντιστοιχεί σε εταιρεία του ΓΕΜΗ (π.χ. είναι φυσικό πρόσωπο): "
                "η επωνυμία του αναδόχου είναι το όνομά του.")
        st.stop()
    first_names = relations.first_name_keys(awards)
    matches = {m["name"]: m["match"] for m in relations.registry_matches(pair["last"], pair["first"], profile, first_names)}
    st.markdown(f"**{profile['legal_type']}**, ίδρυση {profile['start']}, {profile['address']}")
    st.dataframe(pd.DataFrame([{**p, "match": matches.get(p["name"], "")} for p in profile["persons"]],
                              columns=["name", "role", "from", "to", "percentage", "match"]),
                 column_config={"name": "Πρόσωπο", "role": "Ιδιότητα", "from": "Από", "to": "Έως",
                                "percentage": "Ποσοστό", "match": "Ταύτιση με τον υπογράφοντα"},
                 hide_index=True, width="stretch")

    sisters = relations.sister_companies(pair["afm"], {**profiles, pair["afm"]: profile})
    sister_awards = awards[(awards["signer_id"] == pair["signer_id"]) & awards["afm"].isin(list(sisters))]
    st.markdown("**Συνδεδεμένοι ανάδοχοι** (κοινά πρόσωπα στο ΓΕΜΗ) με αναθέσεις από τον ίδιο υπογράφοντα")
    if sister_awards.empty:
        st.caption(f"Κανένας, ανάμεσα στους {len(profiles):,} αναδόχους που έχουν ελεγχθεί στο ΓΕΜΗ.".replace(",", "."))
    else:
        st.dataframe(sister_awards.assign(shared=sister_awards["afm"].map(lambda a: ", ".join(sisters[a])),
                                          date=sister_awards["date"].map(format_date))[
                         ["vendor", "afm", "shared", "id", "date", "budget", "description"]],
                     column_config={"vendor": "Ανάδοχος", "afm": "ΑΦΜ", "shared": "Κοινά πρόσωπα", "id": "ΑΔΑ",
                                    "date": "Ημερομηνία", "budget": st.column_config.NumberColumn("Ποσό", format="€ %.0f"),
                                    "description": "Αντικείμενο"},
                     hide_index=True, width="stretch")
