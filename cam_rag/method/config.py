"""Explicit settings for the first CAM-RAG implementation."""

import json
from dataclasses import dataclass
from pathlib import Path


class StageOutputError(ValueError):
    """The model returned an invalid stage result; keep it as a scored failure."""


@dataclass(frozen=True)
class CamConfig:
    nli_model: str
    nli_revision: str
    nli_batch_size: int = 8
    nli_max_length: int = 512
    alignment_threshold: float = 0.5
    contradiction_threshold: float = 0.7
    max_abduction_pairs: int = 8
    mdl_lambda: float = 0.1
    max_depth: int = 2
    noise_weight_margin: float = 0.1
    abduction_max_tokens: int = 768
    generation_max_tokens: int = 1024

    def __post_init__(self):
        if not self.nli_revision or self.nli_revision == "main":
            raise ValueError("Pin nli_revision to a model repository commit")
        if not -1 <= self.alignment_threshold <= 1:
            raise ValueError("alignment_threshold must be in [-1, 1]")
        if not 0 <= self.contradiction_threshold <= 1:
            raise ValueError("contradiction_threshold must be in [0, 1]")
        if self.mdl_lambda < 0 or not 0 <= self.noise_weight_margin <= 1:
            raise ValueError("Invalid MDL penalty or noise weight margin")
        for key in ("nli_batch_size", "nli_max_length", "max_abduction_pairs",
                    "abduction_max_tokens", "generation_max_tokens"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive")
        if self.max_depth < 0:
            raise ValueError("max_depth cannot be negative")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
