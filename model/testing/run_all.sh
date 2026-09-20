#!/usr/bin/env bash
# Runs every stage script in order, saves one log per stage, then
# compiles all of them into a single REPORT.md. Does NOT stop on a
# failed stage - one broken stage shouldn't hide results from the rest.
set -uo pipefail
cd "$(dirname "$0")"

VENV_PY=".venv/bin/python3"
if [ ! -x "$VENV_PY" ]; then
  echo "venv not found at model/testing/.venv - run ./setup_venv.sh first"
  exit 1
fi

RUN_DIR="output/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"

STAGES=(
  01_ingest_gate
  02_acoustic_features
  03_speech_content_classifier
  04_liveness_gate
  05_kintsugi_dam
  06_language_id_and_asr
  07_sentiment
  08_embedding_backbones
  09_fusion
  10_word_frequency
)

for stage in "${STAGES[@]}"; do
  echo "=== running $stage ==="
  "$VENV_PY" "stages/${stage}.py" > "$RUN_DIR/${stage}.log" 2>&1
  code=$?
  echo "    exit code: $code -> $RUN_DIR/${stage}.log"
done

echo
"$VENV_PY" compile_report.py "$RUN_DIR"
echo
echo "Report: $RUN_DIR/REPORT.md"
