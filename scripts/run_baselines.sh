#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# V2 main benchmarks only; other native splits require explicit --input.
# Add --limit N for a smoke run; --output-dir is always explicit.
python -m cam_rag.run \
  --input data/normalized/condambigqa/train.jsonl \
          data/normalized/conditionalqa/dev.jsonl \
          data/normalized/faitheval/inconsistent/test.jsonl \
  "$@"
