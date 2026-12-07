"""CAM-RAG V2: answer-cluster abduction and two-part Shannon MDL splitting."""

from cam_rag.method.config import CamConfig

# One frozen set for every dataset; native answer formats remain task adapters.
PROMPT_VERSIONS = {
    "claim_extraction": "sentence-id-question-constraints-v1",
    "abduction": "joint-cluster-claim-ids-format-repair-v5",
    "generation": "complete-path-anchor-residual-claim-index-v10",
}

__all__ = ["CamConfig", "PROMPT_VERSIONS"]
