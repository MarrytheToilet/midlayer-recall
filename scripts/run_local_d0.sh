#!/usr/bin/env bash
# Run from an ordinary WSL terminal with GPU and network access.
set -euo pipefail

TRACE_QA_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TRACE_QA_ROOT"
TRACE_QA_PYTHON="${TRACE_QA_PYTHON:-python3}"
TRACE_QA_RUN_ID="$(date +%Y%m%dT%H%M%S)_$$"
mkdir -p outputs

# This check reads inventory and queries GPU memory; it does not load weights.
"$TRACE_QA_PYTHON" scripts/run_d0.py --preflight-only \
  --output "outputs/preflight_${TRACE_QA_RUN_ID}"

if [ ! -f data/triviaqa/manifest.json ]; then
  "$TRACE_QA_PYTHON" scripts/prepare_data.py --download --output data/triviaqa
fi

"$TRACE_QA_PYTHON" -u scripts/run_guarded_d0.py \
  --output "outputs/d0_qwen25_05b_guarded_${TRACE_QA_RUN_ID}"
