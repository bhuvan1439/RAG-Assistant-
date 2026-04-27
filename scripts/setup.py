#!/usr/bin/env python3
"""
Setup Script for Telecom RAG Assistant
Downloads datasets, creates directories, and builds initial index
"""
import os
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingestion import DataIngestion
from retrieval import HybridRetriever


def create_directories():
    """Create all required directories"""
    dirs = [
        "data/raw/teleqna",
        "data/processed/docs_cleaned",
        "data/processed/chunks",
        "data/processed/eval",
        "data/metadata",
        "artifacts/index",
        "artifacts/cache",
        "demo_cases",
        "reports",
        "docs"
    ]

    base_dir = Path(__file__).parent.parent

    for dir_path in dirs:
        full_path = base_dir / dir_path
        full_path.mkdir(parents=True, exist_ok=True)
        print(f"[OK] Created: {full_path}")

    return base_dir


def download_teleqna(output_path: Path):
    """
    Download or create sample TeleQnA data

    Note: For full dataset, visit:
    https://github.com/netop-team/TeleQnA
    """
    if output_path.exists():
        print(f"[OK] TeleQnA data already exists at {output_path}")
        return

    # Create sample TeleQnA-style data for demo
    sample_data = [
        {
            "id": "teleqna_001",
            "question": "What is the purpose of RRC Reestablishment procedure in 5G NR?",
            "options": {
                "A": "To establish a new RRC connection from idle mode",
                "B": "To resume SRB1 operation and re-activate security after radio link failure",
                "C": "To reconfigure bearer parameters during connected mode",
                "D": "To perform handover to another gNB"
            },
            "answer": "B",
            "topic": "RRC",
            "explanation": "RRC Reestablishment is used to resume SRB1 and re-activate security when RLF, HO failure, or RRC reconfig failure is detected."
        },
        {
            "id": "teleqna_002",
            "question": "Which layer is responsible for HARQ error correction in 5G NR?",
            "options": {
                "A": "RRC Layer",
                "B": "PDCP Layer",
                "C": "RLC Layer",
                "D": "MAC Layer"
            },
            "answer": "D",
            "topic": "MAC",
            "explanation": "The MAC layer handles HARQ (Hybrid Automatic Repeat Request) for error correction."
        },
        {
            "id": "teleqna_003",
            "question": "What does BLER stand for in wireless communications?",
            "options": {
                "A": "Base Link Error Rate",
                "B": "Block Error Rate",
                "C": "Bearer Layer Error Ratio",
                "D": "Bandwidth Limit Error Rate"
            },
            "answer": "B",
            "topic": "PHY",
            "explanation": "BLER (Block Error Rate) is the ratio of erroneous blocks to total transmitted blocks."
        },
        {
            "id": "teleqna_004",
            "question": "In O-RAN architecture, what does O-DU stand for?",
            "options": {
                "A": "Open Data Unit",
                "B": "Operational Distributed Unit",
                "C": "O-RAN Distributed Unit",
                "D": "Orthogonal Division Unit"
            },
            "answer": "C",
            "topic": "O-RAN",
            "explanation": "O-DU (O-RAN Distributed Unit) handles baseband processing in the disaggregated RAN architecture."
        },
        {
            "id": "teleqna_005",
            "question": "Which RRC state allows fast transition to connected mode in 5G?",
            "options": {
                "A": "RRC_IDLE",
                "B": "RRC_CONNECTED",
                "C": "RRC_INACTIVE",
                "D": "RRC_SUSPENDED"
            },
            "answer": "C",
            "topic": "RRC",
            "explanation": "RRC_INACTIVE state allows fast resume to CONNECTED while maintaining some idle-like characteristics."
        },
        {
            "id": "teleqna_006",
            "question": "What is the typical PRB utilization threshold for congestion detection?",
            "options": {
                "A": "50-60%",
                "B": "70-80%",
                "C": "80-90%",
                "D": "95-100%"
            },
            "answer": "C",
            "topic": "Optimization",
            "explanation": "PRB utilization above 80-90% typically indicates cell congestion requiring attention."
        },
        {
            "id": "teleqna_007",
            "question": "Which interface connects O-RU and O-DU in O-RAN architecture?",
            "options": {
                "A": "E1 Interface",
                "B": "F1 Interface",
                "C": "Open Fronthaul Interface",
                "D": "X2 Interface"
            },
            "answer": "C",
            "topic": "O-RAN",
            "explanation": "Open Fronthaul interface connects the O-RU (Radio Unit) and O-DU (Distributed Unit)."
        },
        {
            "id": "teleqna_008",
            "question": "What does CQI stand for in LTE/5G?",
            "options": {
                "A": "Channel Quality Indicator",
                "B": "Carrier Quality Index",
                "C": "Connection Quality Information",
                "D": "Cell Quality Identifier"
            },
            "answer": "A",
            "topic": "PHY",
            "explanation": "CQI (Channel Quality Indicator) reports downlink channel quality to the gNB for scheduling decisions."
        },
        {
            "id": "teleqna_009",
            "question": "Which parameter is most critical for handover decision in 5G?",
            "options": {
                "A": "PRB Utilization",
                "B": "RSRP/RSRQ measurements",
                "C": "BLER",
                "D": "Throughput"
            },
            "answer": "B",
            "topic": "Mobility",
            "explanation": "RSRP (Reference Signal Received Power) and RSRQ (Quality) are primary measurements for handover decisions."
        },
        {
            "id": "teleqna_010",
            "question": "What is the function of PDCP layer in 5G?",
            "options": {
                "A": "HARQ retransmissions",
                "B": "Ciphering and header compression",
                "C": "Segmentation and concatenation",
                "D": "Scheduling"
            },
            "answer": "B",
            "topic": "PDCP",
            "explanation": "PDCP (Packet Data Convergence Protocol) handles ciphering, integrity protection, and header compression."
        }
    ]

    # Save to file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, indent=2)

    print(f"[OK] Created sample TeleQnA data with {len(sample_data)} questions")
    return len(sample_data)


def create_telecom_docs(output_path: Path):
    """Create sample telecom documentation"""
    if output_path.exists():
        print(f"[OK] Telecom docs already exist at {output_path}")
        return

    docs = [
        {
            "doc_id": "5g_arch_overview",
            "source_name": "5G Architecture Overview",
            "source_type": "technical",
            "title": "5G NR Architecture",
            "section": "Introduction",
            "topic_tags": ["architecture", "5g", "nr"],
            "raw_text": "5G New Radio (NR) architecture consists of gNB (next-generation NodeB) which connects to 5GC (5G Core Network). The gNB handles radio resource management, scheduling, HARQ, and connects to AMF/UPF in the core. Key interfaces include NG-C (control plane) and NG-U (user plane). The architecture supports both NSA (Non-Standalone) and SA (Standalone) deployment modes."
        },
        {
            "doc_id": "interference_guide",
            "source_name": "RF Interference Guide",
            "source_type": "guide",
            "title": "Interference Troubleshooting",
            "section": "Detection Methods",
            "topic_tags": ["interference", "rf", "troubleshooting"],
            "raw_text": "External interference detection involves spectrum analysis, interference scanning, and correlation with counters like uplink interference power. Common sources include passive intermodulation (PIM), external transmitters, repeater issues, and equipment malfunction. Mitigation includes frequency changes, antenna adjustments, and source elimination."
        },
        {
            "doc_id": "mobility_optimization",
            "source_name": "Mobility Optimization Guide",
            "source_type": "guide",
            "title": "Handover Optimization",
            "section": "Parameters",
            "topic_tags": ["mobility", "handover", "optimization"],
            "raw_text": "Key handover parameters include A3 offset (neighbor becomes offset better than serving), Time-to-Trigger (TTT), hysteresis, and cell individual offsets (CIO). Optimization goals include minimizing ping-pong, reducing late/early handovers, and maintaining seamless mobility. KPIs to monitor include HO success rate, ping-pong rate, and radio link failures."
        },
        {
            "doc_id": "capacity_planning",
            "source_name": "Capacity Planning Guide",
            "source_type": "guide",
            "title": "Capacity Management",
            "section": "Metrics",
            "topic_tags": ["capacity", "planning", "optimization"],
            "raw_text": "Capacity planning involves monitoring PRB utilization, active UE count, throughput per user, and traffic patterns. Key thresholds include PRB >80% for congestion, throughput degradation, and scheduling delay increases. Actions include parameter optimization, carrier addition, traffic steering, and network densification."
        }
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for doc in docs:
            f.write(json.dumps(doc) + '\n')

    print(f"[OK] Created {len(docs)} telecom documentation snippets")
    return len(docs)


def build_index(base_dir: Path):
    """Build FAISS + BM25 index"""
    chunks_path = base_dir / "data" / "processed" / "chunks" / "chunks.jsonl"
    index_path = base_dir / "artifacts" / "index"

    if not chunks_path.exists():
        print("[ERROR] No chunks found. Run ingestion first.")
        return False

    print("\nBuilding retrieval index...")
    retriever = HybridRetriever(chunks_path=str(chunks_path))

    print("Building BM25 index...")
    retriever.build_bm25()

    print("Building FAISS index...")
    retriever.build_faiss_index(str(index_path))

    print(f"[OK] Index built successfully with {len(retriever.chunks)} chunks")
    return True


def run_ingestion(base_dir: Path):
    """Run data ingestion pipeline"""
    print("\nRunning data ingestion...")

    ingestion = DataIngestion(chunk_size=500, overlap=0.15)

    data_dir = base_dir / "data"
    output_dir = base_dir / "data"

    stats = ingestion.ingest_all(str(data_dir), str(output_dir))

    print(f"\n[OK] Ingestion complete:")
    print(f"  - Documents processed: {stats['documents_processed']}")
    print(f"  - Chunks created: {stats['chunks_created']}")
    print(f"  - Sources: {list(stats['sources'].keys())}")

    return stats


def main():
    """Main setup function"""
    print("=" * 60)
    print("  Telecom RAG Assistant - Setup")
    print("=" * 60)

    # Create directories
    print("\n[1/5] Creating directories...")
    base_dir = create_directories()

    # Download/create data
    print("\n[2/5] Setting up TeleQnA dataset...")
    teleqna_path = base_dir / "data" / "raw" / "teleqna" / "teleqna.json"
    download_teleqna(teleqna_path)

    # Create telecom docs
    print("\n[3/5] Creating telecom documentation...")
    docs_path = base_dir / "data" / "processed" / "docs_cleaned" / "telecom_docs.jsonl"
    create_telecom_docs(docs_path)

    # Run ingestion
    print("\n[4/5] Running ingestion pipeline...")
    run_ingestion(base_dir)

    # Build index
    print("\n[5/5] Building retrieval index...")
    build_index(base_dir)

    # Create .env if not exists
    env_path = base_dir / ".env"
    if not env_path.exists():
        with open(env_path, 'w') as f:
            f.write("# Get your free API key from https://console.groq.com\n")
            f.write("GROQ_API_KEY=your_groq_api_key_here\n")
        print(f"\n[OK] Created .env file - Add your Groq API key!")

    print("\n" + "=" * 60)
    print("  Setup Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Add your Groq API key to .env file")
    print("2. Run: streamlit run app.py")
    print("3. Open http://localhost:8501 in your browser")
    print("\nGet Groq API key: https://console.groq.com/keys")


if __name__ == "__main__":
    main()
