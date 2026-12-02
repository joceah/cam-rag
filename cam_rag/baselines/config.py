"""Explicit budgets and method parameters for paper baselines."""

import json
from dataclasses import dataclass
from pathlib import Path


class BaselineOutputError(ValueError):
    """A generated intermediate result cannot be used by the method."""


@dataclass(frozen=True)
class BaselineConfig:
    astute_iterations: int
    astute_internal_max_tokens: int
    astute_consolidation_max_tokens: int
    faithful_mining_max_tokens: int
    faithful_chunk_words: int
    faithful_fact_top_k: int
    faithful_context_top_k: int
    faithful_embedding_model: str
    faithful_embedding_revision: str

    def __post_init__(self):
        for key in ("astute_iterations", "astute_internal_max_tokens", "astute_consolidation_max_tokens",
                    "faithful_mining_max_tokens", "faithful_chunk_words", "faithful_fact_top_k",
                    "faithful_context_top_k"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not self.faithful_embedding_model or not self.faithful_embedding_revision:
            raise ValueError("FaithfulRAG requires an explicit embedding model and revision")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
