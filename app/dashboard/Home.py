import streamlit as st
import logging

from app.data_ingestion.embeddings import VectorStore
from app.config import DEMO_MODE
from app.assistant import chat
from app.assistant.tools import ContractTools, contracts_frame

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="CitizenGov | Δημόσιες Προμήθειες",
    page_icon="🏛️",
    layout="wide"
)

st.markdown("""
<style>
    /* Gov.gr color palette */
    :root {
        --gov-blue: #046EC5;
        --gov-green: #00703c;
        --gov-light-gray: #f4f4f4;
        --gov-border: #cccccc;
        --gov-dark: #1d1d1b;
    }

    /* Main background */
    .stApp {
        background-color: #f4f4f4;
    }

    /* Header styling */
    .gov-header {
        background-color: #046EC5;
        color: white;
        padding: 1.5rem 2rem;
        border-radius: 0 0 8px 8px;
        margin: -1rem -1rem 1.5rem -1rem;
    }
    .gov-header h1 {
        color: white !important;
        font-size: 1.8rem;
        margin: 0;
        font-weight: 600;
    }
    .gov-header p {
        color: rgba(255,255,255,0.85);
        font-size: 1rem;
        margin: 0.3rem 0 0 0;
    }

    /* Chat messages */
    .stChatMessage {
        background-color: white;
        border: 1px solid #cccccc;
        border-radius: 6px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #1d1d1b;
    }
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] li,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] span {
        color: white !important;
    }

    /* Chat input */
    .stChatInput > div {
        border-color: #046EC5 !important;
    }
    .stChatInput > div:focus-within {
        border-color: #046EC5 !important;
        box-shadow: 0 0 0 1px #046EC5 !important;
    }

    /* Links */
    a { color: #046EC5; }
    a:hover { color: #00703c; }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="gov-header">
    <h1>CitizenGov</h1>
    <p>Πλοηγός Δημοσίων Προμηθειών με Τεχνητή Νοημοσύνη &mdash; Ανοιχτά Δεδομένα Διαύγειας</p>
</div>
""", unsafe_allow_html=True)

HISTORY_TURNS = 6   # earlier messages sent along for follow-ups


@st.cache_resource
def get_vector_store():
    return VectorStore()


@st.cache_resource(ttl=600)
def get_tools():
    vs = get_vector_store()
    return ContractTools(contracts_frame(vs.list_contracts()),
                         semantic_search=lambda query, n: [c["id"] for c in vs.search_contracts(query, n)])


def answer(question: str, history: list) -> str:
    """Exact queries over every contract, chosen by the model; the queries are shown."""
    text, calls = chat.answer(question, get_tools(), history)
    if calls:
        with st.expander(f"Ερωτήματα που εκτελέστηκαν ({len(calls)})"):
            st.json([{"tool": c["tool"], "arguments": c["arguments"]} for c in calls])
    return text


vs = get_vector_store()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ρωτήστε για δημόσιες δαπάνες... (π.χ. Ποιο υπουργείο έχει τις περισσότερες επισημάνσεις;)"):
    history = st.session_state.messages[-HISTORY_TURNS:]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if DEMO_MODE:
            reply = "**Λειτουργία επίδειξης** – ορίστε στοιχεία πρόσβασης σε LLM στο `.env` για να λειτουργήσει η συνομιλία."
        else:
            with st.spinner("Ανάλυση δεδομένων..."):
                reply = answer(prompt, history)
        st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})

contract_count = f"{vs.collection.count():,}".replace(",", ".")
st.sidebar.markdown(f"""
### CitizenGov

Αυτόνομο σύστημα ελέγχου με ΤΝ που παρακολουθεί **{contract_count} πραγματικές αποφάσεις** από 7 Ελληνικά Υπουργεία μέσω [Διαύγειας](https://diavgeia.gov.gr/).

---

**Υπουργεία υπό Παρακολούθηση:**
- Υπ. Εθνικής Άμυνας
- Υπ. Οικονομικών
- Υπ. Ψηφιακής Διακυβέρνησης
- Υπ. Προστασίας του Πολίτη
- Υπ. Εσωτερικών
- Υπ. Μετανάστευσης και Ασύλου
- Υπ. Παιδείας

---

**Τεχνολογία:**
- ChromaDB + Sentence-Transformers
- GPT-5.x (Azure OpenAI): έλεγχος και ακριβή ερωτήματα στα δεδομένα
""")
