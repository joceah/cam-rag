"""Cosine Top-K and MMR over each question's supplied evidence pool."""

from pathlib import Path

import numpy as np

DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"
DEFAULT_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
ROOT = Path(__file__).resolve().parents[1]


class DenseRetriever:
    def __init__(self, model_name=DEFAULT_MODEL, revision=None, device="cpu"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.revision = revision or (DEFAULT_REVISION if model_name == DEFAULT_MODEL else None)
        self.model = SentenceTransformer(
            model_name, revision=self.revision, device=device,
            cache_folder=str(ROOT / "data/cache/models"),
        )
        self.model.max_seq_length = 512

    def encode_conditions(self, conditions):
        return self.model.encode([QUERY_INSTRUCTION + c for c in conditions],
                                 normalize_embeddings=True, show_progress_bar=False)

    def encode_texts(self, texts):
        """Unprefixed normalized embeddings for answers, support spans and predicates."""
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def candidate_pool(self, query, evidence, pool_size):
        if not evidence:
            return [], np.empty((0, self.model.get_sentence_embedding_dimension()))
        vectors = self.model.encode([f"{d['title']}\n{d['text']}" for d in evidence], batch_size=32,
                                    normalize_embeddings=True, show_progress_bar=False)
        q = self.encode_conditions([query])[0]
        relevance = vectors @ q
        indices = np.argsort(-relevance, kind="stable")[:pool_size]
        return ([{**evidence[i], "retrieval_score": float(relevance[i])} for i in indices], vectors[indices])

    def rank(self, query, evidence, top_k=5, pool_size=20, mmr_lambda=0.5):
        if not evidence:
            raise ValueError("No evidence: attach retrieved passages before running RAG (see README).")
        if not 1 <= top_k <= pool_size or not 0 <= mmr_lambda <= 1:
            raise ValueError("Require 1 <= top_k <= pool_size and 0 <= mmr_lambda <= 1")
        texts = [f"{d['title']}\n{d['text']}" for d in evidence]
        vectors = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        q = self.model.encode([QUERY_INSTRUCTION + query], normalize_embeddings=True, show_progress_bar=False)[0]
        relevance = vectors @ q
        pool = np.argsort(-relevance, kind="stable")[:pool_size].tolist()
        flat = pool[:top_k]
        selected = [pool[0]]
        remaining = pool[1:]
        while remaining and len(selected) < top_k:
            redundancy = (vectors[remaining] @ vectors[selected].T).max(axis=1)
            scores = mmr_lambda * relevance[remaining] - (1 - mmr_lambda) * redundancy
            selected.append(remaining.pop(int(np.argmax(scores))))

        def materialize(indices):
            return [{**evidence[i], "retrieval_score": float(relevance[i])} for i in indices]

        return {"flat": materialize(flat), "mmr": materialize(selected),
                "condition_first": materialize(flat)}
