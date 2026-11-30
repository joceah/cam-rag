#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python -m build_data.fetch "$@"
python -m build_data.normalize
python -m build_data.validate
