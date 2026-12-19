import streamlit as st
import pandas as pd
import plotly.express as px

from app.dashboard.theme import apply_theme
from app.data_ingestion.embeddings import VectorStore
from app.prompts.templates import format_date

TABLE_ROWS = 1_000

st.set_page_config(page_title="Χάρτης Ελέγχου | CitizenGov", page_icon="🏛️", layout="wide")

apply_theme("Χάρτης Ελέγχου", "Αυτόνομο σύστημα ελέγχου με ΤΝ &mdash; εντοπισμός πιθανής απάτης και σπατάλης σε 7 Ελληνικά Υπουργεία")


@st.cache_data(ttl=600)
def load_all_data():
    contracts = VectorStore().list_contracts()
    for c in contracts:
        c["date"] = format_date(c.get("date"))
    return pd.DataFrame(contracts)


df = load_all_data()

if df.empty:
    st.warning("Δεν βρέθηκαν δεδομένα στη βάση. Εκτελέστε πρώτα το ingestion script.")
else:
    col1, col2, col3 = st.columns(3)

    high_count = len(df[df['risk_level'] == 'High']) if 'risk_level' in df.columns else 0
    med_count = len(df[df['risk_level'] == 'Medium']) if 'risk_level' in df.columns else 0

    col1.metric("Αποφάσεις υπό Παρακολούθηση", f"{len(df):,}")
    col2.metric("Υψηλού Κινδύνου", high_count)
    col3.metric("Μεσαίου Κινδύνου", med_count)

    st.markdown("---")
    filter_col1, filter_col2 = st.columns(2)

    RISK_LABEL = {"Υψηλός": "High", "Μεσαίος": "Medium", "Χαμηλός": "Low"}
    RISK_LABEL_REV = {v: k for k, v in RISK_LABEL.items()}

    with filter_col1:
        risk_filter_gr = st.multiselect(
            "Επίπεδο Κινδύνου",
            options=["Υψηλός", "Μεσαίος", "Χαμηλός"],
            default=["Υψηλός", "Μεσαίος"],
        )
        risk_filter = [RISK_LABEL[r] for r in risk_filter_gr]
    with filter_col2:
        ministry_options = sorted(df['organization'].unique()) if 'organization' in df.columns else []
        ministry_filter = st.multiselect(
            "Υπουργείο",
            options=ministry_options,
            default=ministry_options,
        )

    filtered_df = df.copy()
    if risk_filter:
        filtered_df = filtered_df[filtered_df['risk_level'].isin(risk_filter)]
    if ministry_filter and 'organization' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['organization'].isin(ministry_filter)]

    st.markdown(f"### Αποτελέσματα Ελέγχου ({len(filtered_df):,} αποφάσεις)")

    expected_cols = ['id', 'contractor', 'budget', 'amount_warning', 'organization', 'risk_level', 'risk_flags', 'risk_summary', 'date']
    for col in expected_cols:
        if col not in filtered_df.columns:
            if col == 'risk_level':
                filtered_df[col] = 'Low'
            else:
                filtered_df[col] = ''

    # Streamlit cannot style tens of thousands of rows: show the riskiest
    shown = filtered_df.assign(score=pd.to_numeric(filtered_df.get('risk_score', 0), errors='coerce').fillna(0))
    shown = shown.sort_values(['score', 'budget'], ascending=False).head(TABLE_ROWS)
    if len(filtered_df) > TABLE_ROWS:
        st.caption(f"Εμφανίζονται οι {TABLE_ROWS:,} αποφάσεις με τα περισσότερα σήματα κινδύνου από τις {len(filtered_df):,}.")
    display_df = shown[['contractor', 'budget', 'amount_warning', 'organization', 'risk_level', 'risk_flags', 'risk_summary', 'date']].copy()
    display_df['risk_level'] = display_df['risk_level'].map(RISK_LABEL_REV).fillna(display_df['risk_level'])
    display_df = display_df.rename(columns={
        'contractor': 'Ανάδοχος',
        'budget': 'Προϋπολογισμός',
        'amount_warning': 'Έλεγχος ποσού',
        'organization': 'Υπουργείο',
        'risk_level': 'Κίνδυνος',
        'risk_flags': 'Σήματα',
        'risk_summary': 'Αιτιολόγηση',
        'date': 'Ημερομηνία',
    })

    def highlight_risk(row):
        color = ''
        risk = row['Κίνδυνος']
        if risk == 'Υψηλός':
            color = 'background-color: rgba(200, 50, 50, 0.15)'
        elif risk == 'Μεσαίος':
            color = 'background-color: rgba(200, 150, 0, 0.15)'
        elif risk == 'Χαμηλός':
            color = 'background-color: rgba(0, 112, 60, 0.08)'
        return [color] * len(row)

    st.dataframe(
        display_df.style.apply(highlight_risk, axis=1),
        width="stretch",
        height=400,
    )

    if high_count > 0 or med_count > 0:
        st.markdown("---")
        chart_col1, chart_col2 = st.columns(2)

        gov_colors = {'Υψηλός': '#c83232', 'Μεσαίος': '#c89600', 'Χαμηλός': '#00703c'}

        chart_df = df.copy()
        chart_df['risk_gr'] = chart_df['risk_level'].map(RISK_LABEL_REV).fillna(chart_df['risk_level'])

        with chart_col1:
            st.markdown("### Επισημάνσεις ανά Υπουργείο")
            anomaly_df = chart_df[chart_df['risk_level'].isin(['High', 'Medium'])]
            fig_bar = px.bar(
                anomaly_df,
                x='organization',
                y='budget',
                color='risk_gr',
                hover_data=['contractor'],
                color_discrete_map=gov_colors,
                labels={'organization': 'Υπουργείο', 'budget': 'Ποσό (€)', 'risk_gr': 'Κίνδυνος'},
            )
            fig_bar.update_layout(
                plot_bgcolor='white',
                paper_bgcolor='#f4f4f4',
                xaxis_tickangle=-25,
                font=dict(color='#1d1d1b'),
                legend_title_text='Κίνδυνος',
            )
            st.plotly_chart(fig_bar, width="stretch")

        with chart_col2:
            st.markdown("### Κατανομή Κινδύνου")
            risk_counts = chart_df['risk_gr'].value_counts().reset_index()
            risk_counts.columns = ['Κίνδυνος', 'Πλήθος']
            fig_pie = px.pie(
                risk_counts,
                values='Πλήθος',
                names='Κίνδυνος',
                color='Κίνδυνος',
                color_discrete_map=gov_colors,
            )
            fig_pie.update_layout(
                paper_bgcolor='#f4f4f4',
                font=dict(color='#1d1d1b'),
                legend_title_text='Κίνδυνος',
            )
            st.plotly_chart(fig_pie, width="stretch")
