#!/usr/bin/env bash
# One-time setup: creates model/testing/.venv and installs everything
# from model/requirements.txt plus the venv-affecting extras discovered
# during manual testing (peft, torchcodec - see requirements.txt for why).
set -euo pipefail
cd "$(dirname "$0")"

# Prefer Python 3.12: TensorFlow (needed for the TRILLsson embedding
# backbone) has no wheel yet for very new interpreters (3.14 at time of
# writing this harness), and 3.12 is broadly well-supported by every
# other dependency here too. Falls back to whatever `python3` resolves
# to if 3.12 isn't installed - the TensorFlow install step below
# degrades gracefully either way (see non_semantic/embedding_backbones.py,
# TRILLsson is optional/skippable).
PYTHON_BIN="python3"
if command -v python3.12 >/dev/null 2>&1; then
  PYTHON_BIN="python3.12"
elif [ -x /opt/homebrew/bin/python3.12 ]; then
  PYTHON_BIN="/opt/homebrew/bin/python3.12"
fi
echo "using interpreter: $("$PYTHON_BIN" --version) ($PYTHON_BIN)"

"$PYTHON_BIN" -m venv .venv
./.venv/bin/pip install -q --upgrade pip
./.venv/bin/pip install -q "setuptools<81"

# Install everything except TensorFlow separately anyway, even on 3.12:
# pip's resolver aborts the ENTIRE `-r` install if even one line is
# unsatisfiable, so keeping TF isolated means a future Python bump that
# breaks TF availability again degrades to a warning, not a hard stop.
grep -v -E "^tensorflow" ../requirements.txt > /tmp/mm_testing_requirements_no_tf.txt
./.venv/bin/pip install -q -r /tmp/mm_testing_requirements_no_tf.txt
rm -f /tmp/mm_testing_requirements_no_tf.txt

if ./.venv/bin/pip install -q "tensorflow>=2.15" "tensorflow-hub>=0.16"; then
  echo "tensorflow installed - TRILLsson available"
else
  echo
  echo "WARNING: tensorflow install failed (no wheel yet for this Python version, most likely)."
  echo "TRILLsson will be unavailable; emotion2vec and everything else is unaffected."
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo
  echo "WARNING: system ffmpeg not found. Kintsugi DAM's audio decoding"
  echo "(via torchcodec) needs real ffmpeg shared libraries, not just the"
  echo "pip package. Install with: brew install ffmpeg"
fi

echo
echo "venv ready at model/testing/.venv - run ./run_all.sh next."
