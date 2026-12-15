# testing/

Runs every pipeline stage against a real audio file
(`testing/Audiofile/*.mp3` or `*.wav`) and compiles a report. Built after
manual testing found three real bugs that only surfaced against real
audio and a full transcript - synthetic test data missed all three:

1. The speech-content classifier passed a file path to a transformers
   pipeline that silently needs `ffmpeg` internally.
2. Kintsugi DAM's `pipeline.py` does `from model import Classifier` - a
   bare import that collided with this project's own top-level package,
   which was named `model` at the time (since renamed to `backend.models`).
3. Transcript sentiment crashed past ~512 tokens on a real (multi-minute)
   transcript; `truncation=True` alone wasn't enough.

All three are fixed in the actual source, not just worked around here.

## Setup (once)

    ./setup_venv.sh

Also needs system ffmpeg for Kintsugi DAM's audio decoding:

    brew install ffmpeg

## Run everything

    ./run_all.sh

Writes one log per stage to `output/<timestamp>/`, then compiles
`output/<timestamp>/REPORT.md`. A failed stage doesn't stop the rest -
you get results for every stage that can run.

## Run one stage

    .venv/bin/python3 stages/05_kintsugi_dam.py

## Skipping the slow embedding-backbone downloads

    TESTING_SKIP_HEAVY_EMBEDDINGS=1 ./run_all.sh

emotion2vec and TRILLsson each pull 1GB+. On a throttled connection this
can take hours (observed: ~3h estimated for emotion2vec alone). Skip
them for a fast run; drop the env var when you have bandwidth to spare.

## Stages

| # | Stage | What it exercises |
|---|---|---|
| 01 | `ingest_gate` | Preprocessing + quality gate (SNR, clipping, VAD, speech-content check) |
| 02 | `acoustic_features` | eGeMAPS v02 extraction + pause/timing stats |
| 03 | `speech_content_classifier` | Speech-vs-music classifier in isolation |
| 04 | `liveness_gate` | Anti-spoof check (Spectra-AASIST3) |
| 05 | `kintsugi_dam` | Depression/anxiety backbone |
| 06 | `language_id_and_asr` | Whisper language ID + transcription + IndicLID refinement |
| 07 | `sentiment` | Transcript sentiment (includes the long-text regression case) |
| 08 | `embedding_backbones` | emotion2vec + TRILLsson (skippable, see above) |
| 09 | `fusion` | Acoustic-primary + sentiment-boost fusion logic, using representative real outputs |
| 10 | `word_frequency` | Negative/positive word frequency on the real transcript (feeds the report's auto-summary) |
| 11 | `hume_expression` | **Not run by `./run_all.sh`** — see below |

Each script is standalone and prints its own results, ending with a
`STAGE_STATUS: PASS|FAIL|SKIP` line that `compile_report.py` parses.

## Hume AI Expression Measurement (stage 11) — opt-in, cloud, benchmark only

Unlike every other stage, this one sends audio to a third-party cloud
API (Hume AI) rather than running locally. Per project decision it is:

- **Not** included in `run_all.sh`'s stage list — run it explicitly.
- **Not** wired into `frontend/`, which handles real end-user
  audio and must keep it on-device.
- Only ever run against the local test fixture in this folder.

To run it:

    .venv/bin/pip install hume_expression_measurement
    cp .env.example .env    # then edit .env and paste in your real write/read keys
    .venv/bin/python3 stages/11_hume_expression.py

`.env` is gitignored — your keys never get committed. **Never paste a
real key into `.env.example`** — that file is tracked by git; only
`.env` is ignored. Hume's "Expression Measurement" product issues
separately scoped Write/Read keys (see your org's API Keys dashboard);
this stage submits audio for measurement, a write-type operation, so it
reads `HUME_API_KEY_WRITE`. (Or skip the file and set it inline for one
run: `HUME_API_KEY_WRITE=your-key .venv/bin/python3 stages/11_hume_expression.py`.)

It streams the test clip at real-time (<=1x) speed per the API's own
rate limit, so a 120s clip takes ~120s regardless of local compute
speed — that's a protocol constraint, not a bug.

## Test fixture

Stages that need audio pull the first file found in `testing/Audiofile/`
and cache a 120s trimmed segment at `_trimmed_clip.wav` (gitignored,
regenerated automatically). Drop in any real recording to test against
a different one - just delete `_trimmed_clip.wav` to force a re-trim.
