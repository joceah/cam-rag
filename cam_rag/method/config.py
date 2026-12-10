"""Explicit, unfrozen settings for CAM-RAG V2."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


class StageOutputError(ValueError):
    """The model returned an invalid stage result; keep it as a scored failure."""


@dataclass(frozen=True)
class CamConfig:
    claim_batch_size: int = 10
    claim_max_answers: int = 3
    claim_max_tokens: int = 4096
    soft_assignment_margin: float = 0.03
    cluster_sim_threshold: float = 0.85
    abduction_top_clusters: int = 4
    mdl_lambda: float = 0.1
    max_depth: int = 1
    noise_weight_margin: float = 0.1
    abduction_max_tokens: int = 768
    generation_max_tokens: int = 2048
    recover_claims: bool = False
    def __post_init__(self):
        if not 0 < self.cluster_sim_threshold <= 1:
            raise ValueError("cluster_sim_threshold must be in (0, 1]")
        if not 0 <= self.soft_assignment_margin <= 2:
            raise ValueError("soft_assignment_margin must be in [0, 2]")
        if not math.isfinite(self.mdl_lambda) or self.mdl_lambda < 0 or not math.isfinite(self.noise_weight_margin) or self.noise_weight_margin < 0:
            raise ValueError("Invalid MDL penalty or noise weight margin")
        for key in ("claim_batch_size", "claim_max_answers", "claim_max_tokens", "abduction_top_clusters",
                    "abduction_max_tokens", "generation_max_tokens"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive")
        if self.max_depth < 0:
            raise ValueError("max_depth cannot be negative")
        if self.abduction_top_clusters < 2:
            raise ValueError("abduction_top_clusters must be at least two")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
