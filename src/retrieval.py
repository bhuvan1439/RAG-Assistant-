"""
Hybrid Retrieval Module - BM25 + FAISS Dense Retrieval
"""
import json
import pickle
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss

from config import (
    EMBEDDING_MODEL, EMBEDDING_DIM, TOP_K_RETRIEVAL,
    BM25_TOP_K, FAISS_TOP_K, FUSION_WEIGHT_BM25,
    FUSION_WEIGHT_DENSE, CHUNK_SIZE
)


class HybridRetriever:
    """Hybrid retrieval combining BM25 lexical and FAISS dense retrieval"""

    def __init__(self, chunks_path: Optional[str] = None, index_path: Optional[str] = None):
        self.embedding_model = None
        self.bm25 = None
        self.faiss_index = None
        self.chunks = []
        self.chunk_map = {}  # chunk_id -> chunk
        self.id_to_idx = {}  # chunk_id -> index
        self.corpus_texts = []

        self.bm25_top_k = BM25_TOP_K
        self.faiss_top_k = FAISS_TOP_K
        self.fusion_bm25_weight = FUSION_WEIGHT_BM25
        self.fusion_dense_weight = FUSION_WEIGHT_DENSE

        if chunks_path:
            self.load_chunks(chunks_path)

    def load_embedding_model(self):
        """Load sentence transformer model"""
        if self.embedding_model is None:
            print(f"Loading embedding model: {EMBEDDING_MODEL}...")
            self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
            print("Embedding model loaded.")

    def load_chunks(self, chunks_path: str):
        """Load chunks from JSONL file"""
        self.chunks = []
        self.corpus_texts = []

        with open(chunks_path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                if line.strip():
                    chunk = json.loads(line)
                    self.chunks.append(chunk)
                    self.chunk_map[chunk["chunk_id"]] = chunk
                    self.id_to_idx[chunk["chunk_id"]] = idx

                    # Create embedding text with metadata
                    embed_text = self._prepare_embed_text(chunk)
                    self.corpus_texts.append(embed_text)

        print(f"Loaded {len(self.chunks)} chunks")

    def _prepare_embed_text(self, chunk: Dict[str, Any]) -> str:
        """Prepare text for embedding with metadata prefix"""
        parts = []

        if chunk.get("title"):
            parts.append(f"Title: {chunk['title']}")
        if chunk.get("section"):
            parts.append(f"Section: {chunk['section']}")
        if chunk.get("topic_tags"):
            tags = chunk["topic_tags"] if isinstance(chunk["topic_tags"], list) else [chunk["topic_tags"]]
            if tags and tags[0]:
                parts.append(f"Topics: {', '.join(tags)}")
        if chunk.get("chunk_text"):
            parts.append(chunk["chunk_text"])

        return " | ".join(parts)

    def build_bm25(self):
        """Build BM25 index"""
        print("Building BM25 index...")
        # Tokenize corpus
        tokenized_corpus = [text.lower().split() for text in self.corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        print("BM25 index built.")

    def build_faiss_index(self, index_path: Optional[str] = None):
        """Build FAISS vector index"""
        self.load_embedding_model()

        print("Building FAISS index...")
        if not self.corpus_texts:
            raise ValueError("Cannot build FAISS index: no corpus texts loaded")

        # Generate embeddings in batches
        batch_size = 64
        all_embeddings = []

        for i in range(0, len(self.corpus_texts), batch_size):
            batch = self.corpus_texts[i:i + batch_size]
            embeddings = self.embedding_model.encode(
                batch,
                show_progress_bar=True,
                convert_to_numpy=True
            )
            all_embeddings.append(embeddings)

        # Combine embeddings
        embeddings_matrix = np.vstack(all_embeddings).astype(np.float32)

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings_matrix)

        # Build flat index (for small corpus < 100k)
        self.faiss_index = faiss.IndexFlatIP(embeddings_matrix.shape[1])
        self.faiss_index.add(embeddings_matrix)

        print(f"FAISS index built with {embeddings_matrix.shape[0]} vectors")

        # Save if path provided
        if index_path:
            saved = self.save_index(index_path, embeddings_matrix)
            if not saved:
                print("Warning: FAISS index save skipped due to filesystem restrictions.")

    def save_index(self, index_path: str, embeddings_matrix: np.ndarray) -> bool:
        """Save index and metadata"""
        try:
            path = Path(index_path)
            path.mkdir(parents=True, exist_ok=True)

            # Save FAISS index
            faiss.write_index(self.faiss_index, str(path / "faiss.index"))

            # Save metadata
            metadata = {
                "id_to_idx": self.id_to_idx,
                "chunk_map": self.chunk_map,
                "embeddings_shape": embeddings_matrix.shape
            }
            with open(path / "metadata.json", 'w') as f:
                json.dump(metadata, f)

            # Save embeddings for caching
            np.save(path / "embeddings.npy", embeddings_matrix)

            print(f"Index saved to {index_path}")
            return True
        except Exception as e:
            print(f"Warning: Could not persist FAISS index at {index_path}: {e}")
            return False

    def load_index(self, index_path: str):
        """Load pre-built index"""
        path = Path(index_path)

        self.faiss_index = faiss.read_index(str(path / "faiss.index"))

        with open(path / "metadata.json", 'r') as f:
            metadata = json.load(f)
            self.id_to_idx = metadata["id_to_idx"]
            self.chunk_map = {k: v for k, v in metadata["chunk_map"].items()}

        print(f"Index loaded from {index_path}")

    def _bm25_search(self, query: str, top_k: int) -> List[Tuple[str, float]]:
        """BM25 lexical search"""
        if not self.bm25:
            return []

        query_tokens = query.lower().split()
        scores = self.bm25.get_scores(query_tokens)

        # Get top-k indices
        top_indices = np.argsort(scores)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                chunk_id = list(self.id_to_idx.keys())[idx]
                results.append((chunk_id, float(scores[idx])))

        return results

    def _dense_search(self, query: str, top_k: int) -> List[Tuple[str, float]]:
        """FAISS dense vector search"""
        if not self.faiss_index:
            return []

        self.load_embedding_model()

        # Encode query
        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True
        ).astype(np.float32)
        faiss.normalize_L2(query_embedding)

        # Search
        scores, indices = self.faiss_index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                chunk_id = self.chunks[idx]["chunk_id"]
                results.append((chunk_id, float(score)))

        return results

    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """Min-max normalize scores"""
        if not scores:
            return scores

        min_score = min(scores)
        max_score = max(scores)

        if max_score == min_score:
            return [0.5] * len(scores)

        return [(s - min_score) / (max_score - min_score) for s in scores]

    def _fuse_results(self, bm25_results: List[Tuple[str, float]],
                      dense_results: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        """Fuse BM25 and dense results with weighted scoring"""
        fused_scores = {}

        # Add BM25 scores
        for chunk_id, score in bm25_results:
            fused_scores[chunk_id] = self.fusion_bm25_weight * score

        # Add dense scores
        for chunk_id, score in dense_results:
            if chunk_id in fused_scores:
                fused_scores[chunk_id] += self.fusion_dense_weight * score
            else:
                fused_scores[chunk_id] = self.fusion_dense_weight * score

        # Sort by fused score
        sorted_results = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)

        return sorted_results

    def retrieve(self, query: str, top_k: int = TOP_K_RETRIEVAL,
                 filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Hybrid retrieval: BM25 + Dense + Fusion

        Args:
            query: Search query
            top_k: Number of results to return
            filters: Optional metadata filters

        Returns:
            List of ranked chunk results with metadata
        """
        # Get candidates from both retrievers
        bm25_results = self._bm25_search(query, self.bm25_top_k)
        dense_results = self._dense_search(query, self.faiss_top_k)

        # Normalize scores
        if bm25_results:
            bm25_scores = self._normalize_scores([s for _, s in bm25_results])
            bm25_results = [(cid, score) for (cid, _), score in zip(bm25_results, bm25_scores)]

        if dense_results:
            dense_scores = self._normalize_scores([s for _, s in dense_results])
            dense_results = [(cid, score) for (cid, _), score in zip(dense_results, dense_scores)]

        # Fuse results
        fused_results = self._fuse_results(bm25_results, dense_results)

        # Apply filters if provided
        if filters:
            filtered_results = []
            for chunk_id, score in fused_results:
                chunk = self.chunk_map.get(chunk_id, {})
                match = True
                for key, value in filters.items():
                    if key not in chunk:
                        match = False
                        continue

                    chunk_value = chunk[key]
                    if isinstance(value, list):
                        if isinstance(chunk_value, list):
                            if not any(v in chunk_value for v in value):
                                match = False
                        else:
                            if chunk_value not in value:
                                match = False
                    elif chunk_value != value:
                        match = False
                if match:
                    filtered_results.append((chunk_id, score))
            fused_results = filtered_results

        # Return top-k with full chunk data
        results = []
        for chunk_id, score in fused_results[:top_k]:
            chunk = self.chunk_map.get(chunk_id, {}).copy()
            chunk["score"] = score
            chunk["citation_label"] = f"[{chunk.get('source_name', 'Unknown')}: {chunk.get('section', 'N/A')}]"
            results.append(chunk)

        return results

    def retrieve_for_rca(self, symptoms: List[str], top_k: int = 10) -> List[Dict[str, Any]]:
        """Specialized retrieval for RCA queries"""
        # Build query from symptoms
        query = " ".join(symptoms) + " root cause troubleshooting RAN"

        # Use RCA-specific filters
        filters = {
            "topic_tags": ["alarm", "troubleshooting", "kpi", "interference", "congestion"]
        }

        return self.retrieve(query, top_k=top_k, filters=filters)

    def retrieve_for_anomaly(self, kpi_name: str, pattern: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Specialized retrieval for anomaly explanations"""
        query = f"{kpi_name} {pattern} anomaly detection optimization"

        return self.retrieve(query, top_k=top_k)


def initialize_retriever(chunks_path: str, index_path: str, build_index: bool = True) -> HybridRetriever:
    """Initialize and build/load the retriever"""
    retriever = HybridRetriever(chunks_path=chunks_path)

    if build_index:
        retriever.build_bm25()
        retriever.build_faiss_index(index_path)
    else:
        retriever.load_index(index_path)

    return retriever


if __name__ == "__main__":
    print("Hybrid Retriever module loaded")
