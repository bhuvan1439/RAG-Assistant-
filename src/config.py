"""
Configuration and Constants for Telecom RAG Assistant
"""
import os
from dotenv import load_dotenv
from pathlib import Path

# Load .env from project root (parent of src)
BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")

# API Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
GROQ_MODEL = "llama-3.3-70b-versatile"  # Updated from deprecated llama-3.1-70b-versatile

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
DEMO_CASES_DIR = os.path.join(BASE_DIR, "demo_cases")

# Chunking Configuration
CHUNK_SIZE = 500  # tokens
CHUNK_OVERLAP = 0.15  # 15% overlap

# Retrieval Configuration
TOP_K_RETRIEVAL = 20
TOP_K_RERANKED = 5
BM25_TOP_K = 25
FAISS_TOP_K = 25
FUSION_WEIGHT_BM25 = 0.45
FUSION_WEIGHT_DENSE = 0.55

# Embedding Configuration
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384

# Anomaly Detection Configuration
ANOMALY_ZSCORE_THRESHOLD = 3.0
ANOMALY_MIN_CONSECUTIVE = 2
ROLLING_WINDOW = 20

# LLM Generation Configuration
TEMPERATURE = 0.1
MAX_TOKENS = 1200

# RCA Configuration
RCA_TOP_CAUSES = 3
MIN_EVIDENCE_SCORE = 0.3

# KPI Targets
KPI_TARGETS = {
    "MRR": 0.75,
    "TOP_K_ACCURACY": 0.85,
    "RECALL": 0.85,
    "ACCURACY": 0.80,
    "FAITHFULNESS": 0.90
}
