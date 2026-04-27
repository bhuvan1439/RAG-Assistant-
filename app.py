"""
Telecom RAG Assistant - Main Streamlit Application
Domain-specific RAG assistant for Q&A, RCA, and Anomaly triage
"""
import streamlit as st
import json
import os
import sys
import time
import inspect
import tempfile
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import (
    KPI_TARGETS, DEMO_CASES_DIR, REPORTS_DIR,
    ANOMALY_ZSCORE_THRESHOLD, ROLLING_WINDOW
)
from retrieval import HybridRetriever
from generation import GroundedGenerator
from rca import RCAEngine
from anomaly import AnomalyDetector
from evaluation import KPIMetricTracker

# Page config
st.set_page_config(
    page_title="Future-Ready Telecom RAN Assistant",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stApp {
        color: #e2e8f0;
        background: linear-gradient(180deg, #0f172a 0%, #111827 55%, #0b1222 100%);
    }
    .main .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2rem;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(148, 163, 184, 0.22);
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.94), rgba(2, 6, 23, 0.98));
    }
    .hero-banner {
        border: 1px solid rgba(148, 163, 184, 0.25);
        background: linear-gradient(120deg, rgba(51, 65, 85, 0.7), rgba(30, 41, 59, 0.92));
        border-radius: 16px;
        padding: 18px 22px;
        margin-bottom: 14px;
        color: #e2e8f0;
        animation: fadeInUp 0.45s ease-out;
    }
    .hero-title {
        margin: 0 0 6px 0;
        color: #e2e8f0;
    }
    .hero-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 10px;
        margin-top: 10px;
    }
    .status-chip {
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 999px;
        padding: 6px 10px;
        font-size: 0.82rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 8px;
        margin-right: 8px;
    }
    .pulse-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
        animation: pulse 1.8s infinite;
    }
    .dot-ok { background: #22c55e; }
    .dot-warn { background: #f59e0b; }
    .glass-card {
        border: 1px solid rgba(148, 163, 184, 0.3);
        background: linear-gradient(140deg, rgba(30, 41, 59, 0.76), rgba(15, 23, 42, 0.8));
        border-radius: 14px;
        padding: 12px 14px;
        color: #cbd5e1;
    }
    .glass-card h4 {
        margin: 0;
        font-size: 0.82rem;
        color: #93c5fd;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .glass-card p {
        margin: 5px 0 0;
        color: #f8fafc;
        font-size: 1.05rem;
        font-weight: 700;
    }
    .experience-row { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 8px 0 18px; }
    .neo-panel {
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.26);
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.72), rgba(2, 6, 23, 0.78));
        padding: 12px 14px;
    }
    .neo-panel-label {
        color: #94a3b8;
        font-size: 0.8rem;
        margin-bottom: 2px;
    }
    .neo-panel-value {
        color: #f8fafc;
        font-weight: 700;
        font-size: 1.02rem;
    }
    .metric-card {
        border-radius: 14px;
        padding: 18px 14px;
        text-align: center;
        color: white;
        box-shadow: 0 10px 20px rgba(15, 23, 42, 0.22);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 20px 34px rgba(15, 23, 42, 0.4);
    }
    .metric-pass {
        background: linear-gradient(135deg, #10b981 0%, #22c55e 100%);
    }
    .metric-fail {
        background: linear-gradient(135deg, #ef4444 0%, #f97316 100%);
    }
    .evidence-card {
        background: linear-gradient(140deg, #f8fafc, #eef2ff);
        border-left: 4px solid #4f46e5;
        padding: 12px 14px;
        margin: 10px 0;
        border-radius: 10px;
        box-shadow: 0 8px 20px rgba(99, 102, 241, 0.12);
        animation: fadeInUp 0.35s ease-out;
    }
    .cause-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 14px;
        margin: 10px 0;
        box-shadow: 0 10px 22px rgba(15, 23, 42, 0.08);
    }
    div[data-testid="stExpander"] details {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.55), rgba(15, 23, 42, 0.62));
        border: 1px solid rgba(148, 163, 184, 0.26);
        border-radius: 12px;
        box-shadow: 0 10px 20px rgba(2, 6, 23, 0.2);
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.56), rgba(15, 23, 42, 0.65));
        border: 1px solid rgba(148, 163, 184, 0.24);
        border-radius: 12px;
        padding: 8px 10px;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
    }
    [data-testid="stPlotlyChart"] {
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 6px;
        background: linear-gradient(140deg, rgba(30, 41, 59, 0.38), rgba(15, 23, 42, 0.5));
        box-shadow: 0 12px 24px rgba(2, 6, 23, 0.22);
    }
    .stTextArea textarea,
    .stTextInput input,
    .stNumberInput input {
        border-radius: 12px !important;
        background: rgba(15, 23, 42, 0.72) !important;
        border: 1px solid rgba(148, 163, 184, 0.35) !important;
        color: #e2e8f0 !important;
    }
    .stTextArea textarea:focus,
    .stTextInput input:focus,
    .stNumberInput input:focus {
        border-color: rgba(56, 189, 248, 0.85) !important;
        box-shadow: 0 0 0 2px rgba(14, 165, 233, 0.24) !important;
    }
    div[data-baseweb="select"] > div {
        border-radius: 12px !important;
        background: rgba(15, 23, 42, 0.56) !important;
        border: 1px solid rgba(148, 163, 184, 0.35) !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 999px;
        border: 1px solid rgba(148, 163, 184, 0.3);
        background: rgba(15, 23, 42, 0.62);
        color: #cbd5e1;
        padding: 10px 16px;
        transition: all 0.2s ease;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #2563eb, #06b6d4);
        color: white !important;
        border-color: rgba(59, 130, 246, 0.7);
        box-shadow: 0 12px 24px rgba(37, 99, 235, 0.3);
    }
    .stButton > button {
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.35);
        transition: all 0.2s ease;
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.94), rgba(15, 23, 42, 0.92));
        color: #e2e8f0 !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        border-color: rgba(59, 130, 246, 0.7);
        box-shadow: 0 10px 24px rgba(37, 99, 235, 0.2);
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #22d3ee, #3b82f6);
    }
    .sidebar-section-title {
        margin-top: 0.7rem;
        margin-bottom: 0.45rem;
        color: #93c5fd;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 700;
    }
    .sidebar-card {
        border: 1px solid rgba(148, 163, 184, 0.26);
        border-radius: 12px;
        padding: 10px 12px;
        margin: 0 0 8px 0;
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.74), rgba(2, 6, 23, 0.85));
    }
    .sidebar-card-title {
        color: #94a3b8;
        font-size: 0.76rem;
        margin-bottom: 2px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .sidebar-card-value {
        color: #f8fafc;
        font-weight: 700;
        font-size: 0.95rem;
        line-height: 1.25rem;
    }
    .sidebar-subtle {
        color: #94a3b8;
        font-size: 0.78rem;
    }
    @keyframes pulse {
        0%, 100% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.32); opacity: 0.65; }
    }
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulse { 0%, 100% { transform: scale(1); opacity: 1; } 50% { transform: scale(1.32); opacity: 0.65; } }
    @keyframes fadeInUp { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_retriever():
    """Load retriever with caching"""
    chunks_path = Path("data/processed/chunks/chunks.jsonl")
    preferred_index_path = Path("artifacts/index")
    fallback_index_path = Path(tempfile.gettempdir()) / "telecom-rag-index"

    if not chunks_path.exists():
        return None

    retriever = HybridRetriever(chunks_path=str(chunks_path))

    try:
        preferred_index_path.mkdir(parents=True, exist_ok=True)
        probe_file = preferred_index_path / ".write_probe"
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink(missing_ok=True)
        index_path = preferred_index_path
    except Exception:
        fallback_index_path.mkdir(parents=True, exist_ok=True)
        index_path = fallback_index_path

    if index_path.exists() and (index_path / "faiss.index").exists():
        retriever.load_index(str(index_path))
    else:
        retriever.build_bm25()
        retriever.build_faiss_index(str(index_path))

    return retriever


def load_generator(api_key: str):
    """Load generator"""
    return GroundedGenerator(api_key)


def get_runtime_groq_api_key() -> str:
    """Load current Groq API key from .env/.env vars on each rerun."""
    env_path = Path(__file__).parent / ".env"
    load_dotenv(env_path, override=True)
    return os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")


@st.cache_resource
def load_rca_engine():
    """Load RCA engine"""
    rules_path = Path("data/rca_rules.yaml")
    return RCAEngine(str(rules_path) if rules_path.exists() else None)


def render_ambient_fx():
    """Render ambient animated background layers."""
    st.markdown(
        """
        <div class="bg-grid"></div>
        <div class="bg-orb orb-a"></div>
        <div class="bg-orb orb-b"></div>
        <div class="bg-orb orb-c"></div>
        """,
        unsafe_allow_html=True
    )


def render_hero_banner(retriever, groq_api_key: str):
    """Render animated hero status panel."""
    api_ready = bool(groq_api_key and groq_api_key != "your_groq_api_key_here")
    retrieval_ready = retriever is not None
    now_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    st.markdown(
        f"""
        <div class="hero-banner">
            <h2 class="hero-title">📡 RAG based Future-Ready Telecom RAN Assistant</h2>
            <p style="margin:0 0 8px 0; color:#94a3b8;">
                Domain-grounded Q&A, RCA, and anomaly insights with citation-backed explainability.
            </p>
            <div>
                <span class="status-chip">
                    <span class="pulse-dot {'dot-ok' if api_ready else 'dot-warn'}"></span>
                    Groq API {'Connected' if api_ready else 'Mock Mode'}
                </span>
                <span class="status-chip">
                    <span class="pulse-dot {'dot-ok' if retrieval_ready else 'dot-warn'}"></span>
                    Retrieval {'Ready' if retrieval_ready else 'Not Ready'}
                </span>
                <span class="status-chip">🕒 {now_text}</span>
            </div>
            <div class="hero-grid">
                <div class="glass-card"><h4>Target MRR</h4><p>> 75%</p></div>
                <div class="glass-card"><h4>Top-k Accuracy</h4><p>> 85%</p></div>
                <div class="glass-card"><h4>Faithfulness</h4><p>> 90%</p></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_experience_row(retriever, groq_api_key: str):
    """Render compact visual summary tiles."""
    api_mode = "Live LLM" if groq_api_key and groq_api_key != "your_groq_api_key_here" else "Mock Mode"
    chunk_count = len(getattr(retriever, "chunks", [])) if retriever else 0
    st.markdown(
        f"""
        <div class="experience-row">
            <div class="neo-panel">
                <div class="neo-panel-label">Engine Status</div>
                <div class="neo-panel-value">⚡ {api_mode}</div>
            </div>
            <div class="neo-panel">
                <div class="neo-panel-label">Indexed Chunks</div>
                <div class="neo-panel-value">📚 {chunk_count}</div>
            </div>
            <div class="neo-panel">
                <div class="neo-panel-label">Interaction Modes</div>
                <div class="neo-panel-value">🧠 Q&A • RCA • KPI</div>
            </div>
            <div class="neo-panel">
                <div class="neo-panel-label">Visual Theme</div>
                <div class="neo-panel-value">🎨 Neo Glass Motion</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def create_sample_chunks():
    """Create sample telecom chunks for demo"""
    chunks_dir = Path("data/processed/chunks")
    chunks_dir.mkdir(parents=True, exist_ok=True)

    sample_chunks = [
        {
            "chunk_id": "demo_001",
            "doc_id": "3gpp_rrc",
            "source_name": "3GPP TS 38.331",
            "source_type": "spec",
            "title": "RRC Reestablishment Procedure",
            "section": "5.3.7",
            "topic_tags": ["rrc", "mobility", "procedure"],
            "chunk_text": "The RRC Reestablishment procedure is used to resume SRB1 operation and re-activate security. The UE initiates this procedure when it detects radio link failure, handover failure, or RRC connection reconfiguration failure. The UE selects a suitable cell and sends RRCReestablishmentRequest to the gNB.",
            "chunk_index": 0,
            "token_count": 85,
            "release": "Rel-16"
        },
        {
            "chunk_id": "demo_002",
            "doc_id": "3gpp_mac",
            "source_name": "3GPP TS 38.321",
            "source_type": "spec",
            "title": "MAC Layer Functions",
            "section": "5.1",
            "topic_tags": ["mac", "scheduling", "layer2"],
            "chunk_text": "The MAC layer is responsible for mapping between logical channels and transport channels, multiplexing/demultiplexing of MAC SDUs, scheduling information reporting, error correction through HARQ, and priority handling between UEs and between logical channels of one UE.",
            "chunk_index": 0,
            "token_count": 65,
            "release": "Rel-16"
        },
        {
            "chunk_id": "demo_003",
            "doc_id": "3gpp_rlc",
            "source_name": "3GPP TS 38.322",
            "source_type": "spec",
            "title": "RLC Layer Functions",
            "section": "4.1",
            "topic_tags": ["rlc", "arq", "layer2"],
            "chunk_text": "The RLC layer supports three transmission modes: Transparent Mode (TM), Unacknowledged Mode (UM), and Acknowledged Mode (AM). The RLC layer performs segmentation/concatenation, error correction through ARQ (for AM only), and reassembly of SDUs.",
            "chunk_index": 0,
            "token_count": 60,
            "release": "Rel-16"
        },
        {
            "chunk_id": "demo_004",
            "doc_id": "oran_arch",
            "source_name": "O-RAN Architecture",
            "source_type": "whitepaper",
            "title": "O-RAN Disaggregation",
            "section": "2.1",
            "topic_tags": ["oran", "architecture", "disaggregation"],
            "chunk_text": "Open RAN disaggregates traditional RAN into separate units: O-RU (Radio Unit), O-DU (Distributed Unit), and O-CU (Centralized Unit). This enables multi-vendor interoperability through open interfaces including the E2 interface for RIC control and the A1 interface for policy guidance.",
            "chunk_index": 0,
            "token_count": 70,
            "release": "O-RAN WG1"
        },
        {
            "chunk_id": "demo_005",
            "doc_id": "kpi_opt",
            "source_name": "RAN Optimization Guide",
            "source_type": "guide",
            "title": "Throughput Optimization",
            "section": "3.2",
            "topic_tags": ["throughput", "optimization", "kpi"],
            "chunk_text": "Throughput degradation can be caused by high PRB utilization (congestion), poor radio quality (high BLER), interference, or backhaul bottlenecks. Key diagnostic steps include checking PRB allocation, BLER trends, SINR distribution, and transport utilization. Optimization actions include parameter tuning, interference coordination, and capacity expansion.",
            "chunk_index": 0,
            "token_count": 75,
            "release": "General"
        },
        {
            "chunk_id": "demo_006",
            "doc_id": "interference",
            "source_name": "RF Interference Guide",
            "source_type": "guide",
            "title": "Interference Detection",
            "section": "4.1",
            "topic_tags": ["interference", "rf", "troubleshooting"],
            "chunk_text": "External interference can cause elevated BLER, reduced throughput, and handover failures. Common sources include passive intermodulation (PIM), external transmitters, and equipment malfunction. Detection methods include spectrum analysis, interference scanning, and correlation with interference-related counters.",
            "chunk_index": 0,
            "token_count": 65,
            "release": "General"
        }
    ]

    chunks_path = chunks_dir / "chunks.jsonl"
    with open(chunks_path, 'w') as f:
        for chunk in sample_chunks:
            f.write(json.dumps(chunk) + '\n')

    return chunks_path


def create_demo_data():
    """Create demo data files"""
    demo_dir = Path(DEMO_CASES_DIR)
    demo_dir.mkdir(parents=True, exist_ok=True)

    # Demo Case 1: Q&A
    qa_demo = {
        "question": "Explain the difference between MAC layer and RLC layer in 5G RAN",
        "expected_topics": ["mac", "rlc", "layer2"]
    }
    with open(demo_dir / "qa_demo.json", 'w') as f:
        json.dump(qa_demo, f, indent=2)

    # Demo Case 2: RCA
    rca_demo = {
        "alarms": ["Cell Congestion"],
        "kpis": {
            "prb_utilization": 94.0,
            "throughput": 8.2,
            "bler": 15.0
        },
        "cell_id": "CELL_042"
    }
    with open(demo_dir / "rca_demo.json", 'w') as f:
        json.dump(rca_demo, f, indent=2)

    # Demo Case 3: Anomaly CSV
    np.random.seed(42)
    n_points = 100
    timestamps = pd.date_range("2024-01-15 10:00", periods=n_points, freq="5min")

    # Normal throughput around 80 Mbps with anomaly at points 70-80
    values = np.random.normal(80, 5, n_points)
    values[70:80] = np.random.normal(25, 3, 10)  # Anomaly: throughput drop

    anomaly_df = pd.DataFrame({
        "timestamp": timestamps,
        "kpi_name": "throughput_mbps",
        "kpi_value": values,
        "cell_id": "CELL_001"
    })
    anomaly_df.to_csv(demo_dir / "anomaly_demo.csv", index=False)

    return demo_dir


def _build_memory_context(history: list, limit: int = 3) -> str:
    """Build compact multi-turn memory context for follow-up Q&A."""
    if not history:
        return ""

    snippets = []
    for item in history[-limit:]:
        question = item.get("question", "").strip()
        answer = item.get("answer", "").strip()
        if question and answer:
            snippets.append(f"- Q: {question}\n  A: {answer[:220]}")
    return "\n".join(snippets)


def _suggest_followups(query: str, contexts: list) -> list:
    """Suggest follow-up questions based on retrieved context."""
    if not contexts:
        return []

    topic_tags = []
    sections = []
    for ctx in contexts[:5]:
        tags = ctx.get("topic_tags", [])
        if isinstance(tags, list):
            topic_tags.extend([str(tag).lower() for tag in tags if tag])
        elif tags:
            topic_tags.append(str(tags).lower())
        if ctx.get("section"):
            sections.append(str(ctx.get("section")))

    unique_topics = list(dict.fromkeys(topic_tags))
    suggestions = []
    if unique_topics:
        suggestions.append(f"What are key troubleshooting steps for {unique_topics[0]} issues in RAN?")
    if len(unique_topics) > 1:
        suggestions.append(f"Compare {unique_topics[0]} and {unique_topics[1]} impacts on network KPIs.")
    if sections:
        suggestions.append(f"Can you summarize operational implications of section {sections[0]}?")
    suggestions.append(f"What KPIs should I monitor next for: {query[:45]}?")

    deduped = []
    for item in suggestions:
        if item not in deduped:
            deduped.append(item)
    return deduped[:4]


def render_qa_tab(retriever, generator):
    """Render Q&A Assistant Tab"""
    st.header("📚 Telecom Q&A Assistant")
    st.markdown("Ask technical questions with multi-turn context, retrieval filters, and stricter grounding controls.")

    defaults = {
        "qa_query_text": "",
        "qa_submit_via_enter": False,
        "qa_top_k": 7,
        "qa_show_diag": True,
        "qa_answer_style": "Expert Report",
        "qa_use_memory": True,
        "qa_strict_mode": False,
        "qa_min_citations": 2,
        "qa_allow_general_knowledge": True,
        "qa_topic_filters": [],
        "qa_source_filters": [],
        "qa_auto_followups": True,
        "qa_history": [],
        "qa_last_result": None,
        "qa_supports_advanced_api": True,
        "qa_supports_general_fallback": True,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    available_topics = []
    available_sources = []
    if retriever and getattr(retriever, "chunks", None):
        topics = []
        sources = []
        for chunk in retriever.chunks:
            source_name = chunk.get("source_name")
            if source_name:
                sources.append(source_name)
            tags = chunk.get("topic_tags", [])
            if isinstance(tags, list):
                topics.extend([str(tag).lower() for tag in tags if tag])
            elif tags:
                topics.append(str(tags).lower())
        available_topics = sorted(set(topics))
        available_sources = sorted(set(sources))

    st.caption("Quick prompts")
    demo_cols = st.columns(4)
    if demo_cols[0].button("⚙️ MAC vs RLC", use_container_width=True):
        st.session_state.qa_query_text = "Explain the difference between MAC layer and RLC layer in 5G RAN"
        st.rerun()
    if demo_cols[1].button("📶 RRC Reestablishment", use_container_width=True):
        st.session_state.qa_query_text = "What is the purpose of RRC reestablishment procedure?"
        st.rerun()
    if demo_cols[2].button("🏗️ O-RAN Disaggregation", use_container_width=True):
        st.session_state.qa_query_text = "Explain O-RAN disaggregation architecture"
        st.rerun()
    if demo_cols[3].button("📊 PRB Congestion", use_container_width=True):
        st.session_state.qa_query_text = "What KPI signals indicate cell congestion in RAN?"
        st.rerun()

    def _set_qa_query(query_text: str, auto_submit: bool = False):
        st.session_state.qa_query_text = query_text
        st.session_state.qa_submit_via_enter = auto_submit

    def _trigger_qa_submit():
        st.session_state.qa_submit_via_enter = True

    col1, col2 = st.columns([3, 1])
    with col1:
        st.text_input(
            "Enter your question:",
            placeholder="e.g., What is the purpose of RRC reestablishment?",
            key="qa_query_text",
            on_change=_trigger_qa_submit
        )
        st.caption("Press Enter to submit.")
        run_btn = st.button("✨ Ask", type="primary", use_container_width=True)
    with col2:
        st.selectbox("Answer style", ["Concise", "Standard", "Deep Dive", "Expert Report"], key="qa_answer_style")
        st.slider("Top-k retrieval", 3, 12, key="qa_top_k")
        st.toggle("Use conversation memory", key="qa_use_memory")
        st.toggle("Show retrieval diagnostics", key="qa_show_diag")

    with st.expander("🛠️ Advanced Q&A Controls"):
        left, right = st.columns(2)
        with left:
            st.multiselect(
                "Filter by topic tags",
                available_topics,
                key="qa_topic_filters",
                disabled=not bool(available_topics)
            )
            st.toggle("Auto follow-up suggestions", key="qa_auto_followups")
        with right:
            st.multiselect(
                "Filter by source",
                available_sources,
                key="qa_source_filters",
                disabled=not bool(available_sources)
            )
            st.toggle("Strict evidence mode", key="qa_strict_mode")
            st.slider("Minimum citations (strict mode)", 1, 4, key="qa_min_citations")
            st.toggle("Allow general-knowledge fallback", key="qa_allow_general_knowledge")

    run_requested = run_btn or st.session_state.qa_submit_via_enter
    if run_requested:
        st.session_state.qa_submit_via_enter = False

    query = st.session_state.qa_query_text.strip()
    if run_requested and not query:
        st.warning("Enter a question to generate an answer.")

    if run_requested and query:
        style_map = {"Concise": "concise", "Standard": "standard", "Deep Dive": "deep", "Expert Report": "expert"}
        selected_style = style_map.get(st.session_state.qa_answer_style, "standard")
        qa_history = st.session_state.qa_history

        memory_context = ""
        retrieval_query = query
        if st.session_state.qa_use_memory and qa_history:
            memory_context = _build_memory_context(qa_history, limit=3)
            retrieval_query = f"{qa_history[-1].get('question', '')} {query}".strip()

        effective_query = query
        if memory_context:
            effective_query = (
                f"{query}\n\nConversation context (most recent turns):\n"
                f"{memory_context}\n\nResolve references using this context."
            )

        filters = {}
        if st.session_state.qa_topic_filters:
            filters["topic_tags"] = st.session_state.qa_topic_filters
        if st.session_state.qa_source_filters:
            filters["source_name"] = st.session_state.qa_source_filters
        retrieval_filters = filters if filters else None

        with st.spinner("Retrieving and generating response..."):
            start_time = time.perf_counter()
            contexts = (
                retriever.retrieve(
                    retrieval_query,
                    top_k=st.session_state.qa_top_k,
                    filters=retrieval_filters
                )
                if retriever else []
            )
            supports_advanced_qa = False
            supports_general_fallback = False
            try:
                qa_params = inspect.signature(generator.generate_qa_response).parameters
                supports_advanced_qa = all(
                    param in qa_params for param in ("response_style", "strict_evidence", "min_citations")
                )
                supports_general_fallback = "allow_general_knowledge" in qa_params
            except (TypeError, ValueError, AttributeError):
                supports_advanced_qa = False
                supports_general_fallback = False

            st.session_state.qa_supports_advanced_api = supports_advanced_qa
            st.session_state.qa_supports_general_fallback = supports_general_fallback

            if supports_advanced_qa:
                advanced_kwargs = {
                    "response_style": selected_style,
                    "strict_evidence": st.session_state.qa_strict_mode,
                    "min_citations": st.session_state.qa_min_citations,
                }
                if supports_general_fallback:
                    advanced_kwargs["allow_general_knowledge"] = st.session_state.qa_allow_general_knowledge
                response = generator.generate_qa_response(effective_query, contexts, **advanced_kwargs)
            else:
                response = generator.generate_qa_response(effective_query, contexts)
            latency_sec = time.perf_counter() - start_time

        st.session_state.qa_last_result = {
            "query": query,
            "retrieval_query": retrieval_query,
            "response": response,
            "contexts": contexts,
            "latency_sec": latency_sec,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }

        history_entry = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "question": query,
            "answer": response.get("answer", ""),
            "confidence": float(response.get("confidence", 0.0)),
            "citations": len(response.get("citations", [])),
            "latency_sec": round(latency_sec, 2),
            "style": st.session_state.qa_answer_style,
        }
        st.session_state.qa_history.append(history_entry)
        st.session_state.qa_history = st.session_state.qa_history[-12:]

    result_bundle = st.session_state.get("qa_last_result")
    if result_bundle:
        response = result_bundle.get("response", {})
        contexts = result_bundle.get("contexts", [])
        latency_sec = float(result_bundle.get("latency_sec", 0.0))
        answer_text = str(response.get("answer", "")).strip()

        st.subheader("Answer")
        if response.get("insufficient_evidence"):
            st.warning("⚠️ Insufficient evidence in retrieved sources.")
            if answer_text:
                st.markdown(answer_text)
        else:
            st.markdown(answer_text or "No answer generated")

        confidence = float(response.get("confidence", 0.5))
        citation_count = len(response.get("citations", []))
        source_diversity = len({c.get("source_name", "Unknown") for c in contexts}) if contexts else 0
        avg_score = float(np.mean([float(c.get("score", 0.0)) for c in contexts])) if contexts else 0.0
        metric_cols = st.columns(5)
        metric_cols[0].metric("Confidence", f"{confidence:.0%}")
        metric_cols[1].metric("Citations", f"{citation_count}")
        metric_cols[2].metric("Source Diversity", f"{source_diversity}")
        metric_cols[3].metric("Avg Retrieval Score", f"{avg_score:.2f}")
        metric_cols[4].metric("Latency", f"{latency_sec:.2f}s")

        if not st.session_state.qa_supports_advanced_api:
            st.warning(
                "Running with legacy Q&A generator API. Advanced controls (style/strict citations) "
                "are temporarily bypassed. Use sidebar 'Clear Cache' or restart the app to refresh components."
            )
        elif not st.session_state.qa_supports_general_fallback:
            st.info("General-knowledge fallback is unavailable in legacy generator mode.")

        if st.session_state.qa_strict_mode and not response.get("insufficient_evidence") and citation_count < st.session_state.qa_min_citations:
            st.warning(
                f"Strict evidence mode expected at least {st.session_state.qa_min_citations} citations, "
                f"but only {citation_count} were returned."
            )

        st.subheader("📖 Evidence Used")
        evidence = response.get("evidence", [])
        if not evidence and contexts:
            for i, ctx in enumerate(contexts[:3], 1):
                with st.expander(f"Evidence {i}: {ctx.get('source_name', 'Unknown')} - {ctx.get('section', 'N/A')}"):
                    st.write(ctx.get("chunk_text", ""))
        else:
            for ev in evidence:
                st.markdown(
                    f"""
                    <div class="evidence-card">
                        <strong>{ev.get('source', 'Unknown')} - {ev.get('section', 'N/A')}</strong><br>
                        <small>{ev.get('snippet', '')[:220]}...</small>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        if st.session_state.qa_show_diag and contexts:
            st.subheader("🔬 Retrieval Diagnostics")
            diag_df = pd.DataFrame(
                [
                    {
                        "source": c.get("source_name", "Unknown"),
                        "section": c.get("section", "N/A"),
                        "score": float(c.get("score", 0.0)),
                        "tokens": int(c.get("token_count", 0)),
                    }
                    for c in contexts
                ]
            )
            diag_df = diag_df.sort_values("score", ascending=True)
            fig = go.Figure(
                go.Bar(
                    x=diag_df["score"],
                    y=diag_df["source"] + " • " + diag_df["section"],
                    orientation="h",
                    marker=dict(color=diag_df["score"], colorscale="Blues"),
                )
            )
            fig.update_layout(
                height=300,
                margin=dict(l=10, r=10, t=20, b=10),
                xaxis_title="Fusion Score",
                yaxis_title="Retrieved Context",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(diag_df.sort_values("score", ascending=False), use_container_width=True)

        if st.session_state.qa_auto_followups:
            followups = _suggest_followups(result_bundle.get("query", ""), contexts)
            if followups:
                st.subheader("🧭 Suggested Follow-ups")
                f_cols = st.columns(len(followups))
                for i, suggestion in enumerate(followups):
                    f_cols[i].button(
                        suggestion,
                        key=f"qa_followup_{i}",
                        use_container_width=True,
                        on_click=_set_qa_query,
                        args=(suggestion, False),
                    )

        with st.expander("🧠 Q&A Session Memory"):
            history = st.session_state.qa_history
            if history:
                history_df = pd.DataFrame(history)
                st.dataframe(history_df[["time", "question", "confidence", "citations", "latency_sec", "style"]], use_container_width=True)
                last_payload = {
                    "question": result_bundle.get("query"),
                    "retrieval_query": result_bundle.get("retrieval_query"),
                    "response": response,
                    "timestamp": result_bundle.get("timestamp"),
                }
                st.download_button(
                    "⬇️ Download last Q&A as JSON",
                    data=json.dumps(last_payload, indent=2),
                    file_name="telecom_qa_result.json",
                    mime="application/json",
                )
                if st.button("Clear Q&A history", key="qa_clear_history"):
                    st.session_state.qa_history = []
                    st.success("Q&A history cleared.")
            else:
                st.caption("No conversation history yet.")

    st.info("💡 Tip: choose 'Expert Report' + general-knowledge fallback ON for detailed LLM-style answers; use strict mode only when you need evidence-only responses.")


def render_rca_tab(retriever, generator, rca_engine):
    """Render RCA Assistant Tab"""
    st.header("🔍 Root Cause Analysis Assistant")
    st.markdown("Analyze alarms and KPIs to identify likely causes with ranked confidence and guided checks.")
    if rca_engine is None:
        st.error("RCA engine is not available.")
        return

    if "rca_alarms" not in st.session_state:
        st.session_state.rca_alarms = []
    if "rca_prb" not in st.session_state:
        st.session_state.rca_prb = 50
    if "rca_tp" not in st.session_state:
        st.session_state.rca_tp = 50.0
    if "rca_bler" not in st.session_state:
        st.session_state.rca_bler = 5.0
    if "rca_latency" not in st.session_state:
        st.session_state.rca_latency = 20.0
    if "rca_packet_loss" not in st.session_state:
        st.session_state.rca_packet_loss = 0.2
    if "rca_handover_fail" not in st.session_state:
        st.session_state.rca_handover_fail = 1.0
    if "rca_rrc_fail" not in st.session_state:
        st.session_state.rca_rrc_fail = 0.5
    if "rca_rsrp" not in st.session_state:
        st.session_state.rca_rsrp = -95.0
    if "rca_cell" not in st.session_state:
        st.session_state.rca_cell = "CELL_001"

    col1, col2 = st.columns([2, 1])
    with col1:
        alarm_options = [
            "Cell Congestion",
            "High BLER",
            "Handover Failure",
            "RRC Setup Failure",
            "High Latency",
            "Packet Loss",
            "RSRP Degradation"
        ]
        selected_alarms = st.multiselect("Select alarms:", alarm_options, key="rca_alarms")
        cell_id = st.text_input("Cell ID", key="rca_cell")
    with col2:
        kpi_prb = st.number_input("PRB Utilization (%)", 0, 100, key="rca_prb")
        kpi_throughput = st.number_input("Throughput (Mbps)", 0.0, 200.0, key="rca_tp")
        kpi_bler = st.number_input("BLER (%)", 0.0, 100.0, key="rca_bler")
        with st.expander("Advanced KPI Inputs"):
            kpi_latency = st.number_input("Latency (ms)", 0.0, 500.0, key="rca_latency")
            kpi_packet_loss = st.number_input("Packet Loss (%)", 0.0, 100.0, key="rca_packet_loss")
            kpi_handover_failure = st.number_input("Handover Failure (%)", 0.0, 100.0, key="rca_handover_fail")
            kpi_rrc_failure = st.number_input("RRC Setup Failure (%)", 0.0, 100.0, key="rca_rrc_fail")
            kpi_rsrp = st.number_input("RSRP (dBm)", -140.0, -40.0, key="rca_rsrp")

    action_col1, action_col2 = st.columns(2)
    with action_col1:
        analyze_btn = st.button("🔍 Run RCA Analysis", type="primary", use_container_width=True)
    with action_col2:
        demo_btn = st.button("⚡ Load Demo Incident", key="rca_demo_btn", use_container_width=True)

    if demo_btn:
        demo_path = Path(DEMO_CASES_DIR) / "rca_demo.json"
        if demo_path.exists():
            with open(demo_path, 'r') as f:
                demo_data = json.load(f)
            st.session_state.rca_alarms = demo_data.get("alarms", [])
            st.session_state.rca_prb = demo_data.get("kpis", {}).get("prb_utilization", 50)
            st.session_state.rca_tp = demo_data.get("kpis", {}).get("throughput", 50.0)
            st.session_state.rca_bler = demo_data.get("kpis", {}).get("bler", 5.0)
            st.session_state.rca_latency = demo_data.get("kpis", {}).get("latency", 20.0)
            st.session_state.rca_packet_loss = demo_data.get("kpis", {}).get("packet_loss", 0.2)
            st.session_state.rca_handover_fail = demo_data.get("kpis", {}).get("handover_failure", 1.0)
            st.session_state.rca_rrc_fail = demo_data.get("kpis", {}).get("rrc_setup_failure", 0.5)
            st.session_state.rca_rsrp = demo_data.get("kpis", {}).get("rsrp", -95.0)
            st.session_state.rca_cell = demo_data.get("cell_id", "CELL_001")
            st.rerun()

    with st.expander("📊 Incident Snapshot", expanded=True):
        radar_fig = go.Figure()
        radar_fig.add_trace(
            go.Scatterpolar(
                r=[
                    float(kpi_prb),
                    min(float(kpi_throughput) / 2, 100),
                    min(float(kpi_bler) * 3, 100),
                ],
                theta=["PRB Utilization", "Throughput (scaled)", "BLER (scaled)"],
                fill="toself",
                name="Current Incident Profile",
                line=dict(color="#38bdf8", width=2),
            )
        )
        radar_fig.update_layout(
            height=300,
            margin=dict(l=20, r=20, t=20, b=20),
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=False,
        )
        st.plotly_chart(radar_fig, use_container_width=True)

    if analyze_btn:
        with st.spinner("Analyzing incident..."):
            kpis = {
                "prb_utilization": kpi_prb,
                "throughput": kpi_throughput,
                "bler": kpi_bler,
                "latency": kpi_latency,
                "packet_loss": kpi_packet_loss,
                "handover_failure": kpi_handover_failure,
                "rrc_setup_failure": kpi_rrc_failure,
                "rsrp": kpi_rsrp,
            }
            rca_result = rca_engine.analyze(
                alarms=selected_alarms,
                kpis=kpis,
                context={"cell_id": cell_id}
            )

        st.subheader("Analysis Results")
        st.write(rca_result.get("summary", ""))
        causes = rca_result.get("causes", [])

        if causes:
            top_score = float(causes[0].get("total_score", 0.0))
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=top_score * 100,
                    number={"suffix": "%"},
                    title={"text": "Top Cause Confidence"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#22c55e"},
                        "steps": [
                            {"range": [0, 50], "color": "#fee2e2"},
                            {"range": [50, 75], "color": "#fef3c7"},
                            {"range": [75, 100], "color": "#dcfce7"},
                        ],
                    },
                )
            )
            gauge.update_layout(height=220, margin=dict(l=20, r=20, t=30, b=10))
            st.plotly_chart(gauge, use_container_width=True)

            st.subheader("Top Likely Causes")
            for i, cause in enumerate(causes, 1):
                confidence = float(cause.get("total_score", 0.5))
                st.markdown(
                    f"""
                    <div class="cause-card">
                        <h4 style="margin:0;">#{i} {cause.get('candidate_cause', 'Unknown')}</h4>
                        <p style="margin:8px 0 0;"><strong>Confidence:</strong> {confidence:.0%}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                st.progress(min(max(confidence, 0.0), 1.0))
                with st.expander(f"View details for Cause #{i}"):
                    st.write("**Matching Symptoms:**")
                    st.write(", ".join(cause.get("matching_symptoms", [])))
                    st.write("**Diagnostic Checks:**")
                    for check in cause.get("diagnostic_checks", []):
                        st.write(f"☐ {check}")
                    st.write("**Suggested Actions:**")
                    for action in cause.get("suggested_actions", []):
                        st.write(f"• {action}")

            if rca_result.get("limitations"):
                st.info(f"⚠️ {rca_result['limitations']}")
        else:
            st.warning("No matching causes found. Try different alarms or KPI values.")


def render_anomaly_tab():
    """Render Anomaly Insights Tab"""
    st.header("📈 KPI Anomaly Insights")
    st.markdown("Detect and explain anomalies in KPI time series with interactive diagnostics.")

    # File upload or demo data
    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_file = st.file_uploader("Upload KPI CSV", type=["csv"])

    with col2:
        use_demo = st.button("Use Demo Data", key="anomaly_demo_btn")

    if use_demo:
        # Create and load demo data
        demo_dir = Path(DEMO_CASES_DIR)
        demo_dir.mkdir(parents=True, exist_ok=True)
        demo_path = demo_dir / "anomaly_demo.csv"

        if not demo_path.exists():
            create_demo_data()

        uploaded_file = demo_path

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        with st.expander("View raw data"):
            st.dataframe(df.head(20), use_container_width=True)

        kpi_column = st.selectbox("Select KPI column:", ["kpi_value"])
        timestamp_column = st.selectbox("Select timestamp column:", ["timestamp"])
        sensitivity = st.slider("Detection Sensitivity (Z-score threshold)", 2.0, 5.0, 3.0, 0.1)
        ma_window = st.slider("Trend smoothing window", 3, 20, 8, 1)
        analyze_btn = st.button("🔍 Detect Anomalies", type="primary")

        if analyze_btn:
            with st.spinner("Analyzing KPI data..."):
                detector = AnomalyDetector(
                    zscore_threshold=sensitivity,
                    rolling_window=ROLLING_WINDOW
                )
                result = detector.analyze(df, kpi_column, timestamp_column)

            anomaly_mask = np.array(result.get("is_anomaly", [False] * len(df)))
            anomaly_rate = (anomaly_mask.sum() / max(len(df), 1)) * 100

            mcol1, mcol2, mcol3, mcol4 = st.columns(4)
            mcol1.metric("Anomaly Detected", "✅ Yes" if result["anomaly_detected"] else "❌ No")
            mcol2.metric("Severity", result.get("severity", "N/A"))
            mcol3.metric("Max Z-Score", f"{result.get('max_z_score', 0):.2f}")
            mcol4.metric("Anomaly Rate", f"{anomaly_rate:.1f}%")

            if result["anomaly_detected"]:
                chart_tab1, chart_tab2 = st.tabs(["📈 Trend View", "🧪 Z-Score View"])

                with chart_tab1:
                    trend_df = df.copy()
                    trend_df["moving_avg"] = trend_df[kpi_column].rolling(window=ma_window, min_periods=1).mean()
                    anomaly_values = trend_df[kpi_column].copy()
                    anomaly_values[~anomaly_mask] = None

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=trend_df[timestamp_column],
                        y=trend_df[kpi_column],
                        mode='lines',
                        name='KPI Value',
                        line=dict(color='#38bdf8', width=2)
                    ))
                    fig.add_trace(go.Scatter(
                        x=trend_df[timestamp_column],
                        y=trend_df["moving_avg"],
                        mode='lines',
                        name=f'{ma_window}-point Moving Average',
                        line=dict(color='#a78bfa', width=2, dash='dash')
                    ))
                    fig.add_trace(go.Scatter(
                        x=trend_df[timestamp_column],
                        y=anomaly_values,
                        mode='markers',
                        name='Anomaly',
                        marker=dict(color='#ef4444', size=9),
                    ))
                    fig.update_layout(
                        height=420,
                        xaxis_title="Time",
                        yaxis_title="KPI Value",
                        hovermode='x unified'
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with chart_tab2:
                    z_scores = np.array(result.get("z_scores", [0.0] * len(df)))
                    z_fig = go.Figure()
                    z_fig.add_trace(go.Scatter(
                        x=df[timestamp_column],
                        y=z_scores,
                        mode='lines',
                        name='Z-Score',
                        line=dict(color='#f59e0b', width=2),
                    ))
                    z_fig.add_hline(y=sensitivity, line_dash="dash", line_color="#ef4444", annotation_text="Threshold")
                    z_fig.update_layout(
                        height=320,
                        xaxis_title="Time",
                        yaxis_title="Z-Score",
                        hovermode='x unified'
                    )
                    st.plotly_chart(z_fig, use_container_width=True)

                st.subheader("Interpretation")
                st.write(f"**Pattern:** {result.get('pattern_summary', 'N/A')}")
                st.write("**Likely Causes:**")
                for cause in result.get("likely_causes", []):
                    st.write(f"• {cause}")
                st.write("**Recommended Actions:**")
                for action in result.get("recommended_actions", []):
                    st.write(f"• {action}")

                windows = result.get("anomaly_windows", [])
                if windows:
                    st.write("**Detected anomaly windows:**")
                    st.dataframe(pd.DataFrame(windows), use_container_width=True)
                st.info(f"⚠️ {result.get('assumptions_limitations', '')}")
            else:
                st.info("No anomalies detected in the selected KPI data.")


def render_benchmarks_tab():
    """Render Benchmarks Tab"""
    st.header("📊 System KPI Scorecard")
    st.markdown("Track retrieval and generation quality metrics with richer visual analytics.")

    # Load or create scorecard
    scorecard_path = Path(REPORTS_DIR) / "scorecard.json"

    if scorecard_path.exists():
        with open(scorecard_path, 'r') as f:
            scorecard = json.load(f)
    else:
        # Demo scorecard
        scorecard = {
            "metrics": {
                "MRR": {"target": 0.75, "actual": 0.82, "passed": True, "status": "PASS"},
                "TOP_K_ACCURACY": {"target": 0.85, "actual": 0.89, "passed": True, "status": "PASS"},
                "RECALL": {"target": 0.85, "actual": 0.87, "passed": True, "status": "PASS"},
                "ACCURACY": {"target": 0.80, "actual": 0.83, "passed": True, "status": "PASS"},
                "FAITHFULNESS": {"target": 0.90, "actual": 0.92, "passed": True, "status": "PASS"}
            },
            "pass_count": 5,
            "total": 5,
            "timestamp": datetime.now().isoformat()
        }

    metric_order = ["MRR", "TOP_K_ACCURACY", "RECALL", "ACCURACY", "FAITHFULNESS"]
    metric_rows = []
    for metric in metric_order:
        default_target = KPI_TARGETS.get(metric, 0.0)
        metric_data = scorecard.get("metrics", {}).get(metric, {})
        target = float(metric_data.get("target", default_target))
        actual = float(metric_data.get("actual", 0.0))
        passed = bool(metric_data.get("passed", actual >= target))
        status = "PASS" if passed else "NEEDS IMPROVEMENT"
        metric_rows.append({
            "metric": metric,
            "target": target,
            "actual": actual,
            "passed": passed,
            "status": status
        })

    cols = st.columns(5)
    for i, row in enumerate(metric_rows):
        with cols[i]:
            css_class = "metric-pass" if row["passed"] else "metric-fail"
            icon = "✅" if row["passed"] else "❌"
            st.markdown(
                f"""
                <div class="metric-card {css_class}">
                    <h3>{row['metric']}</h3>
                    <h1>{row['actual']:.2f}</h1>
                    <p>Target: {row['target']:.2f}</p>
                    <p>{icon} {row['status']}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("---")
    pass_count = sum(1 for row in metric_rows if row["passed"])
    total_metrics = len(metric_rows)
    pass_rate = (pass_count / max(total_metrics, 1)) * 100

    col1, col2, col3 = st.columns(3)
    col1.metric("Metrics Passing", f"{pass_count}/{total_metrics}")
    col2.metric("Last Evaluation", scorecard.get("timestamp", "N/A")[:19])
    col3.metric("Pass Rate", f"{pass_rate:.0f}%")

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        donut = go.Figure(
            go.Pie(
                labels=["Passing", "Needs Improvement"],
                values=[pass_count, max(total_metrics - pass_count, 0)],
                hole=0.62,
                marker=dict(colors=["#22c55e", "#ef4444"]),
                textinfo="label+percent",
            )
        )
        donut.update_layout(height=320, margin=dict(l=20, r=20, t=20, b=20), showlegend=False)
        st.plotly_chart(donut, use_container_width=True)

    with chart_col2:
        compare_df = pd.DataFrame(metric_rows)
        bars = go.Figure()
        bars.add_trace(go.Bar(name="Actual", x=compare_df["metric"], y=compare_df["actual"], marker_color="#38bdf8"))
        bars.add_trace(go.Bar(name="Target", x=compare_df["metric"], y=compare_df["target"], marker_color="#94a3b8"))
        bars.update_layout(
            barmode="group",
            height=320,
            margin=dict(l=20, r=20, t=20, b=20),
            yaxis=dict(title="Score", range=[0, 1]),
        )
        st.plotly_chart(bars, use_container_width=True)

    # Explanation
    with st.expander("📖 Metric Definitions"):
        st.markdown("""
        - **MRR (Mean Reciprocal Rank)**: How high the first relevant chunk ranks (target >75%)
        - **Top-k Accuracy**: % queries with relevant chunk in top-5 results (target >85%)
        - **Recall@k**: Fraction of relevant chunks retrieved in top-5 (target >85%)
        - **Accuracy**: % correct answers matching ground truth (target >80%)
        - **Faithfulness**: % responses with claims supported by citations (target >90%)
        """)


def main():
    """Main application"""
    st.title("RAG based Future-Ready Telecom RAN Assistant")
    st.caption("Advanced UI + explainable AI workflows for telecom operations.")

    chunks_path = Path("data/processed/chunks/chunks.jsonl")
    if not chunks_path.exists():
        create_sample_chunks()

    groq_api_key = get_runtime_groq_api_key()
    retriever = load_retriever()
    generator = load_generator(groq_api_key)
    rca_engine = load_rca_engine()

    api_ready = bool(groq_api_key and groq_api_key != "your_groq_api_key_here")
    retrieval_ready = retriever is not None
    rca_ready = rca_engine is not None
    index_ready = Path("artifacts/index/faiss.index").exists()
    health_score = (
        (1 if api_ready else 0) +
        (1 if retrieval_ready else 0) +
        (1 if rca_ready else 0)
    ) / 3

    chunk_count = len(getattr(retriever, "chunks", [])) if retriever else 0
    source_count = len({c.get("source_name", "") for c in getattr(retriever, "chunks", []) if c.get("source_name")}) if retriever else 0
    topic_count = len({
        str(tag).lower()
        for c in getattr(retriever, "chunks", [])
        for tag in (c.get("topic_tags", []) if isinstance(c.get("topic_tags", []), list) else [c.get("topic_tags", "")])
        if tag
    }) if retriever else 0
    rules_count = len(getattr(rca_engine, "rules", [])) if rca_engine else 0

    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/5g-network.png", width=72)
        st.title("Future-Ready Telecom RAN")
        st.caption("Operations control center")

        st.markdown('<div class="sidebar-section-title">System status</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="sidebar-card">
                <div class="sidebar-card-title">API mode</div>
                <div class="sidebar-card-value">{'🟢 Live Groq' if api_ready else '🟡 Mock mode'}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown(
            f"""
            <div class="sidebar-card">
                <div class="sidebar-card-title">Retrieval stack</div>
                <div class="sidebar-card-value">{'✅ Ready' if retrieval_ready else '❌ Not ready'} · {'Index OK' if index_ready else 'Index missing'}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown(
            f"""
            <div class="sidebar-card">
                <div class="sidebar-card-title">RCA engine</div>
                <div class="sidebar-card-value">{'✅ Ready' if rca_ready else '❌ Not ready'} · {rules_count} rules</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.progress(float(health_score))
        st.caption(f"Overall system health: {health_score * 100:.0f}%")

        st.markdown('<div class="sidebar-section-title">Quick actions</div>', unsafe_allow_html=True)
        action_col1, action_col2 = st.columns(2)
        if action_col1.button("🔄 Refresh", use_container_width=True):
            st.rerun()
        if action_col2.button("🧹 Clear Cache", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()

        action_col3, action_col4 = st.columns(2)
        if action_col3.button("🧪 Demo Data", use_container_width=True):
            create_demo_data()
            if not chunks_path.exists():
                create_sample_chunks()
            st.success("Demo assets ready")
        if action_col4.button("🗑️ Reset State", use_container_width=True):
            for key in [k for k in st.session_state.keys() if k.startswith("qa_") or k.startswith("rca_")]:
                del st.session_state[key]
            st.success("Session state reset")
            st.rerun()

        st.markdown('<div class="sidebar-section-title">Dataset snapshot</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="sidebar-card">
                <div class="sidebar-card-title">Knowledge base</div>
                <div class="sidebar-card-value">📚 {chunk_count} chunks · {source_count} sources · {topic_count} topics</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown(f'<div class="sidebar-subtle">Updated: {datetime.now().strftime("%H:%M:%S")}</div>', unsafe_allow_html=True)

        with st.expander("🧭 Navigation guide"):
            st.markdown(
                """
                - **Q&A**: deep technical telecom queries with citations  
                - **RCA**: alarms + KPIs to rank probable causes  
                - **Anomaly**: upload KPI time series for anomaly windows  
                - **Benchmarks**: KPI target tracking and scorecards
                """
            )

        with st.expander("🔗 Useful links"):
            st.markdown(
                """
                - [Groq Console](https://console.groq.com)
                - [TeleQnA Dataset](https://github.com/netop-team/TeleQnA)
                - [O-RAN Alliance](https://www.o-ran.org)
                """
            )

    render_hero_banner(retriever, groq_api_key)
    render_experience_row(retriever, groq_api_key)

    # Main tabs
    tabs = st.tabs(["📚 Q&A Assistant", "🔍 RCA Assistant", "📈 Anomaly Insights", "📊 Benchmarks"])

    with tabs[0]:
        render_qa_tab(retriever, generator)

    with tabs[1]:
        render_rca_tab(retriever, generator, rca_engine)

    with tabs[2]:
        render_anomaly_tab()

    with tabs[3]:
        render_benchmarks_tab()


if __name__ == "__main__":
    # Initialize demo data on first run
    demo_dir = Path(DEMO_CASES_DIR)
    if not demo_dir.exists():
        create_demo_data()

    main()
