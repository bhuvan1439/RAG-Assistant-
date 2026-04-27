"""
Data Ingestion and Chunking Module
Handles loading, cleaning, and chunking telecom documents
"""
import json
import hashlib
import tiktoken
from typing import List, Dict, Any
from pathlib import Path
from tqdm import tqdm

class DataIngestion:
    """Handles data loading and preprocessing"""

    def __init__(self, chunk_size: int = 500, overlap: float = 0.15):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def load_teleqna(self, filepath: str) -> List[Dict[str, Any]]:
        """Load TeleQnA dataset"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        documents = []
        for item in data:
            doc = {
                "doc_id": item.get("id", f"teleqna_{len(documents)}"),
                "source_name": "TeleQnA",
                "source_type": "qa",
                "title": item.get("question", "")[:100],
                "section": item.get("topic", "General"),
                "release_version": "3GPP Rel-16/17",
                "raw_text": json.dumps(item),
                "question": item.get("question", ""),
                "options": item.get("options", []),
                "answer": item.get("answer", ""),
                "topic": item.get("topic", "")
            }
            documents.append(doc)

        return documents

    def load_telecom_docs(self, filepath: str) -> List[Dict[str, Any]]:
        """Load telecom documents from JSONL"""
        documents = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f):
                if line.strip():
                    doc = json.loads(line)
                    doc["doc_id"] = doc.get("doc_id", f"doc_{line_num}")
                    doc["source_type"] = doc.get("source_type", "technical")
                    documents.append(doc)
        return documents

    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if not text:
            return ""

        # Normalize whitespace
        import re
        text = re.sub(r'\s+', ' ', text)

        # Remove page numbers and boilerplate
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        text = re.sub(r'Page \d+ of \d+', '', text)

        # Remove special artifacts
        text = re.sub(r'[^\x00-\x7F]+', '', text)

        return text.strip()

    def chunk_text(self, text: str, doc_id: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Split text into overlapping chunks"""
        tokens = self.tokenizer.encode(text)
        chunks = []

        step = int(self.chunk_size * (1 - self.overlap))

        for i, start in enumerate(range(0, len(tokens), step)):
            end = min(start + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]

            # Decode back to text
            chunk_text = self.tokenizer.decode(chunk_tokens)

            # Create chunk metadata
            chunk_hash = hashlib.md5(chunk_text.encode()).hexdigest()[:12]

            chunk = {
                "chunk_id": f"{doc_id}_chunk_{i}_{chunk_hash}",
                "doc_id": doc_id,
                "chunk_text": chunk_text,
                "chunk_index": i,
                "token_count": len(chunk_tokens),
                "parent_doc_id": doc_id,
                "source_name": metadata.get("source_name", "Unknown"),
                "source_url": metadata.get("source_url", ""),
                "section": metadata.get("section", ""),
                "topic_tags": metadata.get("topic_tags", []),
                "release": metadata.get("release_version", ""),
                "title": metadata.get("title", "")
            }

            chunks.append(chunk)

            if end >= len(tokens):
                break

        return chunks

    def create_chunks_for_context(self, item: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create chunks from TeleQnA item with context"""
        options = item.get("options", {})
        if isinstance(options, dict):
            options_text = chr(10).join([f"{k}) {v}" for k, v in options.items()])
            answer_key = str(item.get("answer", "")).strip()
            answer_text = options.get(answer_key, "")
        elif isinstance(options, list):
            options_text = chr(10).join([f"{i + 1}) {v}" for i, v in enumerate(options)])
            answer_key = str(item.get("answer", "")).strip()
            answer_text = ""
        else:
            options_text = ""
            answer_key = str(item.get("answer", "")).strip()
            answer_text = ""

        explanation = item.get("explanation", "")
        doc_identifier = item.get("doc_id") or item.get("id") or "unknown"
        context_text = f"""
Title: {item.get('question', '')[:80]}
Topic: {item.get('topic', 'General')}
Source: TeleQnA - 3GPP Standards

Question: {item.get('question', '')}

Options:
{options_text}

Correct Answer: {answer_key}
Correct Option Detail: {answer_text}
Explanation: {explanation}
"""
        metadata = {
            "source_name": "TeleQnA",
            "source_type": "qa",
            "section": item.get("topic", "General"),
            "topic_tags": [item.get("topic", "general").lower()],
            "release_version": "3GPP Rel-16/17",
            "title": item.get("question", "")[:80]
        }

        return self.chunk_text(context_text, doc_identifier, metadata)

    def ingest_all(self, data_dir: str, output_dir: str) -> Dict[str, Any]:
        """Ingest all data and create chunks"""
        all_chunks = []
        stats = {
            "documents_processed": 0,
            "chunks_created": 0,
            "sources": {}
        }

        # Process TeleQnA
        teleqna_path = Path(data_dir) / "raw" / "teleqna" / "teleqna.json"
        if teleqna_path.exists():
            teleqna_data = self.load_teleqna(str(teleqna_path))
            for item in tqdm(teleqna_data, desc="Processing TeleQnA"):
                chunks = self.create_chunks_for_context(item)
                all_chunks.extend(chunks)
                stats["documents_processed"] += 1
                stats["sources"]["TeleQnA"] = stats["sources"].get("TeleQnA", 0) + 1

        # Process telecom docs
        docs_path = Path(data_dir) / "processed" / "docs_cleaned" / "telecom_docs.jsonl"
        if docs_path.exists():
            docs = self.load_telecom_docs(str(docs_path))
            for doc in tqdm(docs, desc="Processing telecom docs"):
                text = doc.get("raw_text", "") or doc.get("clean_text", "")
                if text:
                    chunks = self.chunk_text(text, doc["doc_id"], doc)
                    all_chunks.extend(chunks)
                    stats["documents_processed"] += 1
                    stats["sources"][doc.get("source_name", "Unknown")] = \
                        stats["sources"].get(doc.get("source_name", "Unknown"), 0) + 1

        stats["chunks_created"] = len(all_chunks)

        # Save chunks (primary location used by app + backward-compatible legacy location)
        output_paths = [
            Path(output_dir) / "processed" / "chunks" / "chunks.jsonl",
            Path(output_dir) / "chunks" / "chunks.jsonl"
        ]
        for output_path in output_paths:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                for chunk in all_chunks:
                    f.write(json.dumps(chunk) + '\n')

        # Save stats
        stats_path = Path(output_dir) / "metadata" / "ingestion_stats.json"
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats["chunk_output_paths"] = [str(p) for p in output_paths]
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)

        return stats


if __name__ == "__main__":
    ingestion = DataIngestion()
    print("Data ingestion module loaded successfully")
