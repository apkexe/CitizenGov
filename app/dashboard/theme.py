"""
The gov.gr-inspired look shared by the dashboard pages.
"""
import streamlit as st

CSS = """
<style>
    :root {
        --gov-blue: #046EC5;
        --gov-green: #00703c;
        --gov-light-gray: #f4f4f4;
        --gov-border: #cccccc;
        --gov-dark: #1d1d1b;
    }
    .stApp { background-color: #f4f4f4; }

    .gov-header {
        background-color: #046EC5;
        color: white;
        padding: 1.5rem 2rem;
        border-radius: 0 0 8px 8px;
        margin: -1rem -1rem 1.5rem -1rem;
    }
    .gov-header h1 { color: white !important; font-size: 1.8rem; margin: 0; font-weight: 600; }
    .gov-header p { color: rgba(255,255,255,0.85); font-size: 1rem; margin: 0.3rem 0 0 0; }

    /* KPI cards */
    [data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #cccccc;
        border-radius: 6px;
        padding: 1rem;
    }
    [data-testid="stMetricLabel"] { color: #1d1d1b !important; font-weight: 600; }

    /* Sidebar */
    section[data-testid="stSidebar"] { background-color: #1d1d1b; }
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] li,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] span { color: white !important; }

    a { color: #046EC5; }
    a:hover { color: #00703c; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
"""


def apply_theme(title: str, subtitle: str):
    """The page style and its blue header."""
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'''
<div class="gov-header">
    <h1>{title}</h1>
    <p>{subtitle}</p>
</div>
''', unsafe_allow_html=True)
