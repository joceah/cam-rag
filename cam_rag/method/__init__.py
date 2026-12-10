"""Shared CAM modules; V3.1 arbitration and preserved V2 MDL tree implementation."""

from cam_rag.method.config import CamConfig

# One frozen set for every dataset; native answer formats remain task adapters.
PROMPT_VERSIONS = {
    "claim_extraction": "sentence-id-local-condition-v2",
    "abduction": "joint-local-condition-contrast-v6",
    "generation": "complete-path-anchor-residual-claim-index-v10",
}

__all__ = ["CamConfig", "PROMPT_VERSIONS"]
