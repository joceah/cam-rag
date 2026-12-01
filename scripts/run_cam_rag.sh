#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python -m cam_rag.run \
  --input data/normalized/condambigqa/train.jsonl \
          data/normalized/conditionalqa/dev.jsonl \
          data/normalized/faitheval/inconsistent/test.jsonl \
  --methods cam_rag --cam-config configs/cam_rag.json "$@"
