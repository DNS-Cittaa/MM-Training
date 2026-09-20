# model/testing/

Runs every pipeline stage against a real audio file
(`model/Audiofile/*.mp3` or `*.wav`) and compiles a report. Built after
manual testing found three real bugs that only surfaced against real
audio and a full transcript - synthetic test data missed all three:

1. The speech-content classifier passed a file path to a transformers
   pipeline that silently needs `ffmpeg` internally.
2. Kintsugi DAM's `pipeline.py` does `from model import Classifier` - a
   bare import that collided with this project's own top-level `model`
   package.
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

Each script is standalone and prints its own results, ending with a
`STAGE_STATUS: PASS|FAIL|SKIP` line that `compile_report.py` parses.

## Test fixture

Stages that need audio pull the first file found in `model/Audiofile/`
and cache a 120s trimmed segment at `_trimmed_clip.wav` (gitignored,
regenerated automatically). Drop in any real recording to test against
a different one - just delete `_trimmed_clip.wav` to force a re-trim.
