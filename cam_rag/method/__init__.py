"""CAM-RAG V2: answer-cluster abduction and two-part Shannon MDL splitting."""

from cam_rag.method.config import CamConfig

# One frozen set for every dataset; native answer formats remain task adapters.
PROMPT_VERSIONS = {
    "claim_extraction": "sentence-id-question-constraints-v1",
    "abduction": "single-call-top4-joint-binary-constraint-veto-v4",
    "generation": "global-budget-max-claim-claim-first-unsplit-v8",
}

__all__ = ["CamConfig", "PROMPT_VERSIONS"]
