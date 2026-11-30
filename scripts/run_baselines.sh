#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# All examples in these five labeled, evidence-bearing native splits by default.
# Add --limit N for a smoke run; --output-dir is always explicit.
python -m cam_rag.run \
  --input data/normalized/condambigqa/train.jsonl \
          data/normalized/conditionalqa/dev.jsonl \
          data/normalized/faitheval/inconsistent/test.jsonl \
          data/normalized/faitheval/counterfactual/test.jsonl \
          data/normalized/faitheval/unanswerable/test.jsonl \
  "$@"
