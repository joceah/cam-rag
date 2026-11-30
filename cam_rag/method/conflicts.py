"""Symmetric local NLI, conflict discovery, and evidence reliability weights."""

from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class LocalNLI:
    def __init__(self, config, device):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.config, self.device = torch, config, device
        options = {"revision": config.nli_revision, "cache_dir": str(ROOT / "data/cache/nli")}
        self.tokenizer = AutoTokenizer.from_pretrained(config.nli_model, use_fast=False, **options)
        self.model = AutoModelForSequenceClassification.from_pretrained(config.nli_model, **options).to(device).eval()
        self.labels = {str(v).lower(): int(k) for k, v in self.model.config.id2label.items()}
        if set(self.labels) != {"contradiction", "entailment", "neutral"}:
            raise ValueError(f"NLI model must name all three labels, got {self.labels}")

    def predict(self, pairs):
        result = []
        for start in range(0, len(pairs), self.config.nli_batch_size):
            batch = pairs[start:start + self.config.nli_batch_size]
            tokens = self.tokenizer([p[0] for p in batch], [p[1] for p in batch], padding=True,
                                    truncation="longest_first", max_length=self.config.nli_max_length,
                                    return_tensors="pt", verbose=False).to(self.device)
            with self.torch.inference_mode():
                probabilities = self.model(**tokens).logits.float().softmax(dim=-1).cpu().numpy()
            result.extend(probabilities[:, [self.labels[k] for k in ("contradiction", "entailment", "neutral")]])
        return np.asarray(result, dtype=float).reshape(-1, 3)


def discover_conflicts(documents, vectors, nli, config):
    size = len(documents)
    contradiction, entailment = np.zeros((size, size)), np.eye(size)
    similarity = vectors @ vectors.T
    pairs = list(combinations(range(size), 2))
    texts = [f"{d['title']}\n{d['text']}" for d in documents]
    ordered = [(texts[a], texts[b]) for i, j in pairs for a, b in ((i, j), (j, i))]
    if ordered:
        probabilities = nli.predict(ordered)
        for k, (i, j) in enumerate(pairs):
            contra, ent, _ = (probabilities[2*k] + probabilities[2*k+1]) / 2
            contradiction[i, j] = contradiction[j, i] = contra
            entailment[i, j] = entailment[j, i] = ent
    conflicts = [(i, j) for i, j in pairs if similarity[i, j] >= config.alignment_threshold
                 and contradiction[i, j] >= config.contradiction_threshold]
    conflicts.sort(key=lambda p: (-contradiction[p], p))
    trace = [{"evidence_ids": [documents[i]["id"], documents[j]["id"]],
              "similarity": float(similarity[i, j]), "contradiction": float(contradiction[i, j]),
              "entailment": float(entailment[i, j]), "conflict": (i, j) in conflicts}
             for i, j in pairs]
    return contradiction, entailment, conflicts, trace


def reliability_weights(documents, contradiction, entailment):
    """Smoothed semantic consensus; optional explicit source_reliability multiplies it."""
    support = entailment.sum(axis=1) - np.diag(entailment)
    opposition = contradiction.sum(axis=1)
    weights = (1 + support) / (1 + support + opposition)
    for i, doc in enumerate(documents):
        source = doc.get("source_reliability", 1.0)
        if not isinstance(source, (int, float)) or not 0 < source <= 1:
            raise ValueError(f"Invalid source_reliability for {doc['id']}")
        weights[i] *= source
    return weights
