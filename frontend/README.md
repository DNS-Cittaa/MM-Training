# frontend/

A local web demo: record or upload a voice clip in the browser, get a
vocal-biomarker-style screening readout back. Wraps the real pipeline
(`backend/models/common`, `backend/models/non_semantic`, `backend/models/semantic`) but **never
names the underlying models anywhere in the UI or API response** —
only user-facing biomarker categories (mood signal, stress signal,
vocal energy, pitch variability, speech pace, emotional tone).

```
frontend/
  server.py           FastAPI backend: POST /api/analyze + serves static/
  requirements.txt     fastapi, uvicorn, python-multipart
  static/
    index.html
    styles.css
    app.js
```

## Setup

Fastest: reuse `testing/.venv`, which already has every heavy ML
dependency installed (torch, transformers, whisper, etc.) on a
TensorFlow-compatible Python:

```bash
testing/.venv/bin/pip install -r requirements.txt
```

Also needs system `ffmpeg` (already required by `testing/` for
Kintsugi DAM's audio decoding, and used here to normalize whatever
format the browser records to):

```bash
brew install ffmpeg
```

## Run

```bash
testing/.venv/bin/uvicorn server:app --app-dir frontend --reload
```

Then open <http://127.0.0.1:8000>.

## What it does

1. Browser records via `MediaRecorder` (produces webm/opus) or accepts
   an uploaded file.
2. `POST /api/analyze` converts whatever format arrives to 16kHz mono
   WAV via `ffmpeg`, then runs it through the real pipeline:
   - ingest gate (quality check) → abstain if the recording is too
     short/noisy
   - liveness gate → reject if the audio looks synthetic/replayed
   - Kintsugi DAM → mood/stress signal
   - eGeMAPS → vocal energy / pitch variability / speech pace
   - Whisper ASR + sentiment + word-frequency → emotional tone,
     transcript, negative/positive word patterns
3. The JSON response and UI only ever use plain-language biomarker
   labels — no model names anywhere a user could see them.

## Deliberately NOT included here

- **Hume AI Expression Measurement** (`backend/models/non_semantic/hume_backbone.py`)
  is research/benchmark-only per project decision — it sends audio to
  a third-party cloud API, unlike everything else in this demo, which
  stays on-device. It is not imported anywhere in this folder.
- **Crisis detection / escalation** — not implemented anywhere in the
  pipeline yet (see `backend/models/semantic/pipeline.py`). This demo's results
  carry the same screening disclaimer as everywhere else in the
  project; it does not and cannot detect a safety emergency.
- Bipolar/PTSD signals — these require a per-user baseline across
  repeated sessions (`backend/models/non_semantic/baseline_store.py`), which a
  one-shot anonymous web demo has no way to build. Not shown here.

## Illustrative, not validated

`vocal_energy`, `pitch_variability`, and `speech_pace` are bucketed
(Low/Typical/High) against rough, hand-picked guesses at typical adult
speech — not population norms from any study. See `_bucket()` in
`server.py`.
