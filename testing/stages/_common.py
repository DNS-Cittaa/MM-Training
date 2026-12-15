"""Shared helpers for the numbered stage scripts in this folder.

Each stage script is run standalone (`python3 stages/NN_name.py`), so
Python already puts this directory on sys.path — `import _common` just
works from a sibling script without any package machinery.
"""

import os
import sys
import time
from pathlib import Path

STAGES_DIR = Path(__file__).resolve().parent          # testing/stages
TESTING_DIR = STAGES_DIR.parent                        # testing
REPO_ROOT = TESTING_DIR.parent                          # repo root (contains backend/, frontend/, testing/)

sys.path.insert(0, str(REPO_ROOT))

AUDIO_DIR = TESTING_DIR / "Audiofile"
TRIMMED_CLIP_PATH = TESTING_DIR / "_trimmed_clip.wav"
TRANSCRIPT_CACHE_PATH = TESTING_DIR / "_last_transcript.txt"
DOTENV_PATH = TESTING_DIR / ".env"


def _load_dotenv_if_present() -> None:
    """Minimal, dependency-free .env loader — no python-dotenv needed
    for one file of KEY=VALUE lines. Only sets a variable if it isn't
    already in the environment, so an explicit `export` or inline
    `KEY=... python3 ...` always wins over the file.

    testing/.env is gitignored (see .gitignore and
    testing/.gitignore) — a real API key never belongs in a
    tracked file.
    """
    if not DOTENV_PATH.exists():
        return
    for line in DOTENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_dotenv_if_present()


def find_test_audio() -> str:
    candidates = sorted(AUDIO_DIR.glob("*.mp3")) + sorted(AUDIO_DIR.glob("*.wav"))
    if not candidates:
        raise FileNotFoundError(
            f"No audio files found in {AUDIO_DIR} — add a real recording to test against."
        )
    return str(candidates[0])


def get_trimmed_clip_path(start_s: float = 15.0, duration_s: float = 120.0) -> str:
    """Trim a segment from the first real audio file found and cache it
    to disk so every stage reuses identical bytes. Regenerated whenever
    missing, so a fresh checkout just works with no manual setup."""
    if TRIMMED_CLIP_PATH.exists():
        return str(TRIMMED_CLIP_PATH)

    import soundfile as sf

    from backend.models.common.audio_quality import load_audio_mono16k

    path = find_test_audio()
    samples, sr = load_audio_mono16k(path, 16000)
    start = int(start_s * sr)
    end = min(len(samples), int((start_s + duration_s) * sr))
    sf.write(str(TRIMMED_CLIP_PATH), samples[start:end], sr)
    return str(TRIMMED_CLIP_PATH)


def save_transcript(text: str) -> None:
    """Cache the real ASR transcript so later stages (word-frequency
    analysis) can analyze actual session content instead of a fixed
    test fixture."""
    TRANSCRIPT_CACHE_PATH.write_text(text)


def load_transcript() -> str | None:
    if TRANSCRIPT_CACHE_PATH.exists():
        return TRANSCRIPT_CACHE_PATH.read_text()
    return None


class timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.time() - self.t0


def header(title: str) -> None:
    print("=" * 70)
    print(title)
    print("=" * 70)


def stage_status(status: str, detail: str = "") -> None:
    """Must be the LAST thing a stage script prints — compile_report.py
    greps for this exact line to build the summary table."""
    suffix = f": {detail}" if detail else ""
    print(f"STAGE_STATUS: {status}{suffix}")
