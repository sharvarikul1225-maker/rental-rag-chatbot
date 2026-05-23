"""
app.py
------
RentSaathi — Professional UI for the tenant rights chatbot.

Run with:
    streamlit run app.py
"""

import streamlit as st
import sys
import os
import html as html_lib

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.retriever import load_vectorstore
from src.chain import answer

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RentSaathi — Tenant Rights Advisor",
    page_icon="⚖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"], .stApp {
    font-family: 'DM Sans', sans-serif;
    background-color: #F7F5F0;
    color: #1C1C1E;
}

#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
.block-container { padding: 0 !important; max-width: 100% !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #1C2B3A;
    border-right: none;
}
[data-testid="stSidebar"] * { color: #E8E0D5 !important; }
[data-testid="stSidebar"] .stMarkdown p {
    color: #A89F94 !important;
    font-size: 0.82rem;
    line-height: 1.6;
}
[data-testid="stSidebar"] hr { border-color: #2E3F52 !important; margin: 16px 0; }

/* ── Topbar ── */
.topbar {
    background: #FFFFFF;
    border-bottom: 1px solid #E5E0D8;
    padding: 16px 36px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.topbar-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.4rem;
    color: #1C2B3A;
    letter-spacing: -0.02em;
}
.topbar-subtitle {
    font-size: 0.76rem;
    color: #8A8078;
    margin-top: 2px;
}
.topbar-badge {
    background: #E8F0E8;
    color: #2D6A2D;
    font-size: 0.7rem;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 20px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

/* ── Welcome screen ── */
.welcome-wrap {
    text-align: center;
    padding: 20px 20px 10px;
    max-width: 600px;
    margin: 0 auto;
}
.welcome-avatar {
    width: 52px;
    height: 52px;
    background: #1C2B3A;
    border-radius: 14px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-family: 'DM Serif Display', serif;
    font-size: 16px;
    font-weight: 700;
    color: #E8C87A;
    letter-spacing: 0.5px;
    margin-bottom: 18px;
}
.welcome-heading {
    font-family: 'DM Serif Display', serif;
    font-size: 1.45rem;
    color: #1C2B3A;
    margin-bottom: 8px;
    letter-spacing: -0.02em;
}
.welcome-sub {
    color: #6B6560;
    font-size: 0.85rem;
    max-width: 420px;
    margin: 0 auto 16px;
    line-height: 1.6;
}
.suggestions-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: #8A8078;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-bottom: 12px;
}

/* ── Suggestion chips (Streamlit buttons override) ── */
[data-testid="stHorizontalBlock"] .stButton > button {
    background: #FFFFFF !important;
    color: #1C2B3A !important;
    border: 1px solid #DDD8D0 !important;
    border-radius: 8px !important;
    padding: 9px 14px !important;
    font-size: 0.8rem !important;
    font-weight: 400 !important;
    text-align: left !important;
    line-height: 1.4 !important;
    height: auto !important;
    white-space: normal !important;
    transition: all 0.15s ease !important;
}
[data-testid="stHorizontalBlock"] .stButton > button:hover {
    border-color: #1C2B3A !important;
    background: #F0EDE8 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 3px 10px rgba(28,43,58,0.08) !important;
}

/* ── Chat messages ── */
.msg-user {
    display: flex;
    justify-content: flex-end;
    margin: 8px 0;
}
.msg-user-bubble {
    background: #1C2B3A;
    color: #F7F5F0;
    padding: 12px 18px;
    border-radius: 18px 18px 4px 18px;
    max-width: 62%;
    font-size: 0.9rem;
    line-height: 1.6;
}
.msg-bot-row {
    display: flex;
    gap: 12px;
    align-items: flex-start;
    margin: 8px 0;
}
.bot-avatar {
    width: 34px;
    height: 34px;
    min-width: 34px;
    background: #1C2B3A;
    border-radius: 9px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-family: 'DM Serif Display', serif;
    font-size: 11px;
    font-weight: 700;
    color: #E8C87A;
    letter-spacing: 0.5px;
    margin-top: 3px;
}
.msg-bot-bubble {
    background: #FFFFFF;
    border: 1px solid #E5E0D8;
    padding: 16px 20px;
    border-radius: 4px 16px 16px 16px;
    font-size: 0.9rem;
    line-height: 1.7;
    color: #1C1C1E;
    flex: 1;
}

/* ── Sources ── */
.sources-row {
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid #EDE8E2;
}
.sources-label {
    font-size: 0.68rem;
    font-weight: 600;
    color: #9A9288;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-bottom: 7px;
}
.source-tag {
    display: inline-block;
    background: #F0EDE8;
    border: 1px solid #DDD8D0;
    color: #4A4540;
    font-size: 0.72rem;
    padding: 2px 9px;
    border-radius: 4px;
    margin: 2px 3px 2px 0;
    font-weight: 500;
}

/* ── Input bar ── */
.input-bar {
    background: #FFFFFF;
    border-top: 1px solid #E5E0D8;
    padding: 16px 36px 14px;
}
.input-disclaimer {
    text-align: center;
    font-size: 0.7rem;
    color: #B0A89E;
    margin-top: 8px;
}

/* ── Input & Ask button ── */
.stTextInput input {
    border: 1.5px solid #D5CFC7 !important;
    border-radius: 10px !important;
    padding: 12px 16px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.9rem !important;
    background: #F7F5F0 !important;
    color: #1C1C1E !important;
    box-shadow: none !important;
}
.stTextInput input:focus {
    border-color: #1C2B3A !important;
    background: #FFFFFF !important;
    box-shadow: 0 0 0 3px rgba(28,43,58,0.07) !important;
}
div[data-testid="column"]:last-child .stButton > button {
    background: #1C2B3A !important;
    color: #F7F5F0 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 24px !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    width: 100% !important;
    letter-spacing: 0.02em !important;
}
div[data-testid="column"]:last-child .stButton > button:hover {
    background: #2E3F52 !important;
    box-shadow: 0 4px 12px rgba(28,43,58,0.18) !important;
}

/* ── Expander ── */
.streamlit-expanderHeader {
    background: #F4F1EC !important;
    border-radius: 8px !important;
    font-size: 0.8rem !important;
    color: #4A4540 !important;
    font-weight: 500 !important;
}
.streamlit-expanderContent {
    background: #FAFAF8 !important;
    border: 1px solid #E5E0D8 !important;
    border-radius: 0 0 8px 8px !important;
    font-size: 0.8rem !important;
    color: #5A5550 !important;
    line-height: 1.6 !important;
}

/* ── Sidebar content ── */
.sidebar-logo {
    font-family: 'DM Serif Display', serif;
    font-size: 1.25rem;
    color: #E8D9C0 !important;
    padding: 26px 22px 6px;
}
.sidebar-tagline {
    font-size: 0.74rem;
    color: #5A6B7A !important;
    padding: 0 22px 18px;
}
.sidebar-section {
    font-size: 0.65rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.09em !important;
    color: #4A6070 !important;
    padding: 0 22px;
    margin-bottom: 8px;
}
.sidebar-doc {
    background: #243547;
    border-radius: 7px;
    padding: 9px 12px;
    margin: 4px 14px;
    font-size: 0.78rem !important;
    color: #B8B0A8 !important;
    border-left: 3px solid #4A7FA5;
}
.sidebar-stat {
    display: flex;
    justify-content: space-between;
    padding: 5px 0;
    font-size: 0.8rem;
}
.stat-label { color: #6A7D8E !important; }
.stat-value { color: #D8CFC5 !important; font-weight: 500; }

/* Clear button in sidebar */
[data-testid="stSidebar"] .stButton > button {
    background: #243547 !important;
    color: #C8C0B8 !important;
    border: 1px solid #2E4058 !important;
    border-radius: 8px !important;
    font-size: 0.8rem !important;
    padding: 9px 16px !important;
    font-weight: 400 !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: #2E4058 !important;
    color: #E8E0D5 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Load vectorstore ──────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_vectorstore():
    return load_vectorstore()

try:
    with st.spinner("Loading legal knowledge base..."):
        vectorstore = get_vectorstore()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# ── Session state ─────────────────────────────────────────────────────────────

if "history" not in st.session_state:
    st.session_state.history = []
if "prefill" not in st.session_state:
    st.session_state.prefill = ""

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<div class="sidebar-logo">RentSaathi</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-tagline">Indian Tenant Rights Advisor</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Knowledge Base</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-doc">Model Tenancy Act, 2021</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-doc">Maharashtra Rent Control Act, 1999</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section">Session</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="padding: 0 14px;">
        <div class="sidebar-stat">
            <span class="stat-label">Questions asked</span>
            <span class="stat-value">{len(st.session_state.history)}</span>
        </div>
        <div class="sidebar-stat">
            <span class="stat-label">Documents loaded</span>
            <span class="stat-value">2</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""
    <p style="padding: 0 14px; font-size: 0.72rem; color: #4A6070 !important; line-height: 1.6;">
    General legal information only. Not a substitute for professional legal advice.
    </p>
    """, unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.history = []
        st.session_state.prefill = ""
        st.rerun()

# ── Topbar ────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="topbar">
    <div>
        <div class="topbar-title">Tenant Rights Advisor</div>
        <div class="topbar-subtitle">Model Tenancy Act 2021 &nbsp;&middot;&nbsp; Maharashtra Rent Control Act 1999</div>
    </div>
    <div class="topbar-badge">Live</div>
</div>
""", unsafe_allow_html=True)

# ── Suggestions ───────────────────────────────────────────────────────────────

SUGGESTIONS = [
    "What is the maximum security deposit allowed?",
    "Can a landlord enter without permission?",
    "What are valid grounds for eviction?",
    "Who is responsible for repairs?",
    "Can rent be increased during a lease?",
    "What must a rental agreement include?",
]

# ── Chat display ──────────────────────────────────────────────────────────────

if not st.session_state.history:
    st.markdown("""
    <div class="welcome-wrap">
        <div class="welcome-avatar">RS</div>
        <div class="welcome-heading">How can I help you today?</div>
        <div class="welcome-sub">Ask me anything about your rights as a tenant in India. I answer only from legal documents and always cite my sources.</div>
        <div class="suggestions-label">Suggested questions</div>
    </div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    for i, suggestion in enumerate(SUGGESTIONS):
        col = col_a if i % 2 == 0 else col_b
        if col.button(suggestion, key=f"chip_{i}", use_container_width=True):
            st.session_state.prefill = suggestion
            st.rerun()

else:
    for item in st.session_state.history:
        # User bubble
        safe_query = html_lib.escape(item["query"])
        st.markdown(f"""
        <div class="msg-user">
            <div class="msg-user-bubble">{safe_query}</div>
        </div>
        """, unsafe_allow_html=True)

        # Bot avatar
        st.markdown('<div class="msg-bot-row"><div class="bot-avatar">RS</div><div style="flex:1;min-width:0;">', unsafe_allow_html=True)

        # Answer — rendered by st.write, completely safe from injection
        st.markdown('<div class="msg-bot-bubble">', unsafe_allow_html=True)
        st.write(item["result"]["answer"])

        # Sources inside bubble
        if item["result"]["sources"]:
            source_tags = "".join([
                f'<span class="source-tag">{s["source"].replace(".pdf", "")}, p.{s["page"]}</span>'
                for s in item["result"]["sources"]
            ])
            st.markdown(f"""
            <div class="sources-row">
                <div class="sources-label">Sources referenced</div>
                {source_tags}
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)  # close msg-bot-bubble
        st.markdown('</div></div>', unsafe_allow_html=True)  # close flex col + row

        # Expandable excerpts
        if item["result"]["sources"]:
            with st.expander("View source excerpts"):
                for s in item["result"]["sources"]:
                    st.markdown(f"**{s['source']} — Page {s['page']}**")
                    st.markdown(f"> {s['content']}")
                    st.markdown("---")

        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

# ── Input bar ─────────────────────────────────────────────────────────────────

st.markdown('<div class="input-bar">', unsafe_allow_html=True)

prefill_val = st.session_state.pop("prefill", "") if "prefill" in st.session_state else ""

col1, col2 = st.columns([5, 1])
with col1:
    query = st.text_input(
        label="question",
        label_visibility="collapsed",
        value=prefill_val,
        placeholder="Ask a question about your tenant rights in India...",
        key="query_input",
    )
with col2:
    ask = st.button("Ask", use_container_width=True)

st.markdown("""
<div class="input-disclaimer">For informational purposes only — not a substitute for professional legal advice.</div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# ── Handle submit ─────────────────────────────────────────────────────────────

if ask and query.strip():
    with st.spinner("Searching legal documents..."):
        result = answer(query.strip(), vectorstore)
    st.session_state.history.append({"query": query.strip(), "result": result})
    st.rerun()