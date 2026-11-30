#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bash scripts/run_baselines.sh --methods cam_rag --cam-config configs/cam_rag.json "$@"
