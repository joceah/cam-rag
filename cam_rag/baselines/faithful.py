"""FaithfulRAG sentence chunking and self-fact/context cosine alignment.

Follows ContextualAlignmentModule in XMUDeepLIT/Faithful-RAG (9181b113).
Keep sentence boundaries and original passage IDs; never emit upstream's empty chunk.
"""

import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def sentence_chunks(documents, chunk_words, tokenize):
    chunks = []
    for fragment, document in enumerate(documents, 1):
        current, length = [], 0
        for sentence in tokenize(document["text"]):
            size = len(sentence.split())
            if current and length + size > chunk_words:
                chunks.append({"source_id": document["id"], "fragment": fragment, "text": " ".join(current)})
                current, length = [], 0
            current.append(sentence)
            length += size
        if current:
            chunks.append({"source_id": document["id"], "fragment": fragment, "text": " ".join(current)})
    return chunks


def select_aligned(facts, chunks, fact_vectors, chunk_vectors, fact_top_k, context_top_k):
    """Top-k per fact, then global score sort and text deduplication (official policy)."""
    if not facts or not chunks:
        return []
    similarities = np.asarray(fact_vectors) @ np.asarray(chunk_vectors).T
    candidates = []
    for fact_index, scores in enumerate(similarities):
        for index in np.argsort(-scores, kind="stable")[:fact_top_k]:
            candidates.append({**chunks[index], "fact_index": fact_index, "score": float(scores[index])})
    selected, seen = [], set()
    for chunk in sorted(candidates, key=lambda c: -c["score"]):
        if chunk["text"] not in seen:
            selected.append(chunk)
            seen.add(chunk["text"])
        if len(selected) == context_top_k:
            break
    return selected


class FaithfulAligner:
    def __init__(self, config, device):
        import nltk
        from sentence_transformers import SentenceTransformer

        nltk.data.path.insert(0, str(ROOT / "data/cache/nltk"))
        self.tokenizer = nltk.tokenize.PunktTokenizer("english")
        self.config = config
        self.model = SentenceTransformer(config.faithful_embedding_model,
                                         revision=config.faithful_embedding_revision, device=device,
                                         cache_folder=str(ROOT / "data/cache/models"))
        self.lock = threading.Lock()

    def align(self, facts, documents):
        chunks = sentence_chunks(documents, self.config.faithful_chunk_words, self.tokenizer.tokenize)
        if not facts or not chunks:
            return [], chunks
        with self.lock:
            vectors = self.model.encode(facts + [c["text"] for c in chunks],
                                        normalize_embeddings=True, show_progress_bar=False)
        aligned = select_aligned(facts, chunks, vectors[:len(facts)], vectors[len(facts):],
                                 self.config.faithful_fact_top_k, self.config.faithful_context_top_k)
        return aligned, chunks
