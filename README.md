# 📡 Telecom RAG Assistant

A domain-specific Retrieval-Augmented Generation (RAG) assistant for Telecom RAN operations, supporting 3GPP/O-RAN Q&A, root cause analysis, and KPI anomaly detection with citation-backed explainability.

![Telecom RAG](https://img.shields.io/badge/Telecom-RAG-blue)
![Python](https://img.shields.io/badge/Python-3.10+-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 🎯 Problem Statement

Telecom Radio Access Networks (RANs) are growing in complexity, making root cause analysis, anomaly detection, and optimization increasingly difficult. Manual intervention by Subject Matter Experts (SMEs) leads to delays and inefficiencies.

**Our Solution:** A RAG-powered AI copilot that provides grounded, citation-backed answers for telecom engineers.

---

## ✨ Features

### 1. 📚 Telecom Q&A Assistant
- Answer technical questions about 3GPP specs, O-RAN architecture, and RAN concepts
- Grounded responses with source citations
- "Insufficient evidence" handling for out-of-domain queries

### 2. 🔍 Root Cause Analysis (RCA)
- Analyze alarms and KPI snapshots
- Ranked probable causes with confidence scores
- Diagnostic checks and recommended actions

### 3. 📈 Anomaly Detection
- Z-score based statistical detection
- Telecom-aware interpretation
- Actionable optimization recommendations

### 4. 📊 Live Benchmarks
- Real-time KPI scorecard
- MRR, Top-k Accuracy, Recall, Accuracy, Faithfulness tracking
- Transparent evaluation metrics

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────┐
│         Streamlit UI (4 tabs)           │
│   [Q&A] [RCA] [Anomaly] [Benchmarks]    │
└──────────────────┬──────────────────────┘
                   │
          ┌────────▼────────┐
          │  Intent Router  │
          └────────┬────────┘
                   │
      ┌────────────┼────────────┐
      │            │            │
  ┌───▼───┐   ┌───▼───┐   ┌───▼───┐
  │ Q&A   │   │ RCA   │   │Anomaly│
  └───┬───┘   └───┬───┘   └───┬───┘
      │           │           │
      └─────┬─────┴─────┬─────┘
            │
      ┌─────▼─────┐
      │  Hybrid   │
      │ Retrieval │
      │ BM25+FAISS│
      └─────┬─────┘
            │
      ┌─────▼─────┐
      │  Groq LLM │
      │ Llama-3.1 │
      └─────┬─────┘
            │
      ┌─────▼─────┐
      │  Output + │
      │ Citations │
      └───────────┘
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| **Frontend** | Streamlit |
| **Backend** | Python 3.10+ |
| **Vector DB** | FAISS (CPU) |
| **Lexical Search** | BM25 (rank-bm25) |
| **Embeddings** | BGE-small-en-v1.5 |
| **LLM** | Groq API (Llama-3.1-70B) |
| **Anomaly Detection** | scikit-learn + numpy |
| **Visualization** | Plotly |

---

## 📦 Installation

### 1. Clone Repository
```bash
git clone <your-repo-url>
cd telecom-rag-app
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure API Key
```bash
cp .env.example .env
# Edit .env and add your Groq API key
# Get free key at: https://console.groq.com
```

### 4. Run Application
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 📂 Project Structure

```
telecom-rag-app/
├── app.py                       # Main Streamlit application
├── src/
│   ├── config.py                # Configuration and constants
│   ├── ingestion.py             # Data loading and chunking
│   ├── retrieval.py             # Hybrid retrieval (BM25 + FAISS)
│   ├── generation.py            # LLM generation with grounding
│   ├── rca.py                   # Root cause analysis engine
│   ├── anomaly.py               # Anomaly detection module
│   └── evaluation.py            # KPI metrics calculation
├── data/
│   ├── raw/teleqna/             # TeleQnA dataset
│   ├── processed/chunks/        # Processed chunks
│   └── rca_rules.yaml           # RCA rule base
├── artifacts/index/             # FAISS index and metadata
├── demo_cases/                  # Demo scenarios
├── reports/                     # Evaluation reports
└── requirements.txt
```

---

## 🎬 Demo Scenarios

### Scenario 1: Q&A
**Input:** "Explain the difference between MAC layer and RLC layer in 5G RAN"

**Expected Output:**
- Answer with 2-3 citations
- Confidence score ~0.85
- Evidence cards from 3GPP specs

### Scenario 2: RCA
**Input:**
- Alarms: Cell Congestion
- KPIs: PRB=94%, Throughput=8.2 Mbps, BLER=15%

**Expected Output:**
- Top 3 ranked causes
- #1: Cell Congestion (87% confidence)
- Diagnostic checks per cause

### Scenario 3: Anomaly
**Input:** Demo CSV with throughput drop from 80 Mbps to 25 Mbps

**Expected Output:**
- Plotly chart with highlighted anomaly
- Severity: HIGH
- Recommended actions

---

## 📊 KPI Targets

| Metric | Target | Description |
|--------|--------|-------------|
| **MRR** | >75% | Mean Reciprocal Rank |
| **Top-k Accuracy** | >85% | Relevant chunk in top-5 |
| **Recall** | >85% | Coverage of relevant chunks |
| **Accuracy** | >80% | Correct answers |
| **Faithfulness** | >90% | Claims supported by citations |

---

## 🔐 Security & Privacy

- API keys stored in `.env` (not committed to git)
- No sensitive/proprietary telecom data included
- All data is from public sources (TeleQnA, O-RAN whitepapers)
- Input validation on file uploads

See [SECURITY_NOTE.md](SECURITY_NOTE.md) for details.

---

## 🧪 Evaluation

Run evaluation script:
```bash
python src/evaluation.py
```

Outputs:
- `reports/scorecard.json` - KPI metrics
- `reports/retrieval_metrics.json` - Retrieval quality
- `reports/generation_metrics.json` - Generation quality

---

## ⚠️ Limitations

- **RCA Engine:** Rule-based (20 rules); not exhaustive
- **Anomaly Detection:** Statistical only; no multivariate correlation
- **Data:** Demo chunks; production needs full 3GPP/O-RAN corpus
- **Integration:** No live OSS/BSS connection

---

## 🚀 Roadmap

- [ ] Fine-tune embeddings on telecom corpus
- [ ] Add reranker (cross-encoder) for better MRR
- [ ] Expand RCA rules to 50+ patterns
- [ ] Multivariate anomaly detection (Isolation Forest)
- [ ] Multi-turn incident conversation memory
- [ ] Role-based access control

---

## 📄 License

MIT License - See LICENSE file

---

## 👥 Team

Built for Telecom RAG Hackathon 2026

---

## 🙏 Acknowledgments

- TeleQnA Dataset: https://github.com/netop-team/TeleQnA
- O-RAN Alliance: https://www.o-ran.org
- Groq Cloud: https://groq.com

---

## 📞 Support

For issues or questions, please open a GitHub issue.
