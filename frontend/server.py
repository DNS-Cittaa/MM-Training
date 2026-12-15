"""Minimal local web demo: upload or record a voice clip in the browser,
get a vocal-biomarker-style screening readout back.

This wraps the real pipeline (backend/models/common, backend/models/non_semantic,
backend/models/semantic) but deliberately never names the underlying models
anywhere in the API response or UI — only user-facing biomarker
categories (mood signal, stress signal, vocal energy, etc). The report
itself — what it contains and in what order — is defined once in
report_template.py, not assembled ad hoc here.

Run (reusing the already-provisioned testing/.venv is fastest,
since it already has every heavy dependency installed):

    testing/.venv/bin/pip install -r requirements.txt
    testing/.venv/bin/uvicorn server:app --app-dir . --reload

Or from scratch:

    python3 -m venv .venv && .venv/bin/pip install -r ../backend/requirements.txt -r requirements.txt
    .venv/bin/uvicorn server:app --reload

Then open http://127.0.0.1:8000
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

FRONTEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = FRONTEND_DIR.parent  # repo root (contains backend/, frontend/, testing/)
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(FRONTEND_DIR))

from backend.models.common.abstain_gate import quality_derived_confidence  # noqa: E402
from backend.models.common.audio_quality import compute_vad_speech_mask, run_ingest_gate  # noqa: E402
from backend.models.common.config import (  # noqa: E402
    AcousticFeatureConfig,
    IngestGateConfig,
    KintsugiBackboneConfig,
    LanguageIdConfig,
    LivenessGateConfig,
    SemanticConfig,
)
from backend.models.common.language_id import detect_language  # noqa: E402
from backend.models.common.liveness_gate import run_liveness_gate  # noqa: E402
from backend.models.non_semantic.acoustic_features import extract_acoustic_features  # noqa: E402
from backend.models.non_semantic.kintsugi_backbone import run_kintsugi_dam  # noqa: E402
from backend.models.non_semantic.voice_metrics import extract_pitch_stats, extract_spectral_stats  # noqa: E402
from backend.models.semantic.asr import transcribe  # noqa: E402
from backend.models.semantic.transcript_sentiment import analyze_sentiment  # noqa: E402
from backend.models.semantic.word_frequency import analyze_word_frequency  # noqa: E402

from report_template import ReportTemplate, build_report  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vocal_biomarker_demo")

app = FastAPI(title="Vocal Biomarker Analysis (internal demo)")

# Smaller/faster checkpoint than the pipeline's large-v3 production
# default (see backend/models/common/config.py:SemanticConfig) - chosen here so
# the demo UI stays responsive. Override with the WHISPER_MODEL env var.
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "tiny")


def _bucket(value: float, low: float, high: float) -> str:
    """Illustrative 3-way bucketing for display only - NOT a clinically
    validated norm. These thresholds are rough, hand-picked guesses at
    typical adult conversational-speech ranges, not population
    percentiles from any study."""
    if value < low:
        return "Low"
    if value > high:
        return "High"
    return "Typical"


def _convert_to_wav16k(src_path: Path, dst_path: Path) -> None:
    """Browsers record to webm/opus (MediaRecorder), not a format
    soundfile/libsndfile can read directly. ffmpeg handles every input
    format uniformly, so every upload - recorded or picked from disk -
    gets normalized to 16kHz mono WAV before it reaches the pipeline."""
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", str(src_path), "-ar", "16000", "-ac", "1", str(dst_path)],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode(errors="replace")[-500:])


@app.post("/api/analyze")
async def analyze(audio: UploadFile = File(...)):
    with tempfile.TemporaryDirectory() as tmp_dir:
        raw_path = Path(tmp_dir) / f"upload{Path(audio.filename or 'clip.webm').suffix or '.webm'}"
        raw_path.write_bytes(await audio.read())

        wav_path = Path(tmp_dir) / "normalized.wav"
        try:
            _convert_to_wav16k(raw_path, wav_path)
        except Exception:
            logger.exception("audio conversion failed")
            return JSONResponse(
                ReportTemplate(
                    status="error", reason="We couldn't read that audio file. Please try a different recording."
                ).to_dict(),
                status_code=400,
            )

        ingest_cfg = IngestGateConfig()
        try:
            quality, samples, sr = run_ingest_gate(str(wav_path), ingest_cfg)
        except Exception:
            logger.exception("ingest gate crashed")
            return JSONResponse(
                ReportTemplate(status="error", reason="Something went wrong processing that recording.").to_dict(),
                status_code=500,
            )

        if not quality.passed:
            return JSONResponse(
                ReportTemplate(
                    status="insufficient_signal",
                    reason="We couldn't get a reliable reading from this recording. Try recording somewhere quieter, a bit closer to the microphone, and for at least 60-90 seconds.",
                ).to_dict()
            )

        try:
            liveness = run_liveness_gate(samples, sr, LivenessGateConfig())
        except Exception:
            logger.exception("liveness check crashed")
            liveness = None

        if liveness is not None and not liveness.passed:
            return JSONResponse(
                ReportTemplate(
                    status="rejected", reason="This recording could not be verified as live, unprocessed audio."
                ).to_dict()
            )

        measurement_confidence = quality_derived_confidence(quality, ingest_cfg.min_duration_s)

        depression_level = anxiety_level = None
        depression_score = anxiety_score = None
        try:
            kintsugi_cfg = KintsugiBackboneConfig()
            bucketed = run_kintsugi_dam(str(wav_path), kintsugi_cfg)
            if bucketed:
                depression_level = bucketed.get("depression")
                anxiety_level = bucketed.get("anxiety")
            # Second pass for the real continuous score (not fabricated) —
            # Kintsugi's API only returns one format per call.
            continuous_cfg = KintsugiBackboneConfig(quantize=False)
            continuous = run_kintsugi_dam(str(wav_path), continuous_cfg)
            if continuous:
                raw_depression = continuous.get("depression")
                raw_anxiety = continuous.get("anxiety")
                # Despite the model card describing "float values", this
                # mode actually returns torch Tensors, found by testing
                # against a real call rather than trusting the docs.
                depression_score = float(raw_depression) if raw_depression is not None else None
                anxiety_score = float(raw_anxiety) if raw_anxiety is not None else None
        except Exception:
            logger.exception("depression/anxiety signal extraction failed")

        vocal_energy_label = pitch_variability_label = None
        speech_rate_per_s = None
        num_pauses = mean_pause_duration_s = speech_used_s = None
        jitter_pct = shimmer_db = None
        pitch_mean_hz = pitch_stddev_hz = pitch_min_hz = pitch_max_hz = None
        spectral_centroid_hz = zero_crossing_rate = None
        try:
            speech_mask = compute_vad_speech_mask(samples, sr, ingest_cfg.vad_frame_ms, ingest_cfg.vad_aggressiveness)
            features = extract_acoustic_features(samples, sr, speech_mask, ingest_cfg.vad_frame_ms, AcousticFeatureConfig())
            loudness = features.features.get("loudness_sma3_amean", 0.0)
            pitch_var = features.features.get("F0semitoneFrom27.5Hz_sma3nz_stddevNorm", 0.0)
            vocal_energy_label = _bucket(loudness, 0.3, 0.8)
            pitch_variability_label = _bucket(pitch_var, 0.1, 0.3)
            speech_rate_per_s = features.features.get("VoicedSegmentsPerSec")
            jitter_pct = features.features.get("jitterLocal_sma3nz_amean")
            if jitter_pct is not None:
                jitter_pct *= 100
            shimmer_db = features.features.get("shimmerLocaldB_sma3nz_amean")
            num_pauses = features.num_pauses
            mean_pause_duration_s = features.mean_pause_duration_s
            speech_used_s = quality.duration_s * features.speech_ratio

            pitch_stats = extract_pitch_stats(samples, sr)
            pitch_mean_hz, pitch_stddev_hz = pitch_stats.mean_hz, pitch_stats.stddev_hz
            pitch_min_hz, pitch_max_hz = pitch_stats.min_hz, pitch_stats.max_hz

            spectral_stats = extract_spectral_stats(samples, sr)
            spectral_centroid_hz = spectral_stats.centroid_hz
            zero_crossing_rate = spectral_stats.zero_crossing_rate
        except Exception:
            logger.exception("acoustic metric extraction failed")

        emotional_tone_label = emotional_tone_confidence = None
        negative_words: list = []
        positive_words: list = []
        try:
            lang = detect_language(samples, sr, LanguageIdConfig(), WHISPER_MODEL)
            transcript = transcribe(samples, lang.language_code, WHISPER_MODEL)
            if transcript and transcript.text.strip():
                transcript_text = transcript.text

                sentiment = analyze_sentiment(transcript_text, SemanticConfig())
                if sentiment and sentiment.label:
                    emotional_tone_label = sentiment.label.title()
                    emotional_tone_confidence = round(sentiment.score, 2)

                word_freq = analyze_word_frequency(transcript_text)
                negative_words = word_freq.top_negative(6)
                positive_words = word_freq.top_positive(6)
        except Exception:
            logger.exception("transcript-based analysis failed")

        report = build_report(
            duration_s=quality.duration_s,
            estimated_snr_db=quality.estimated_snr_db,
            clipping_fraction=quality.clipping_fraction,
            speech_ratio=quality.speech_ratio,
            depression_level=depression_level,
            depression_score=depression_score,
            anxiety_level=anxiety_level,
            anxiety_score=anxiety_score,
            measurement_confidence=measurement_confidence,
            vocal_energy_label=vocal_energy_label,
            pitch_variability_label=pitch_variability_label,
            emotional_tone_label=emotional_tone_label,
            emotional_tone_confidence=emotional_tone_confidence,
            pitch_mean_hz=pitch_mean_hz,
            pitch_stddev_hz=pitch_stddev_hz,
            pitch_min_hz=pitch_min_hz,
            pitch_max_hz=pitch_max_hz,
            jitter_pct=jitter_pct,
            shimmer_db=shimmer_db,
            speech_rate_per_s=speech_rate_per_s,
            spectral_centroid_hz=spectral_centroid_hz,
            zero_crossing_rate=zero_crossing_rate,
            num_pauses=num_pauses,
            mean_pause_duration_s=mean_pause_duration_s,
            speech_used_s=speech_used_s,
            negative_words=negative_words,
            positive_words=positive_words,
        )
        return JSONResponse(report.to_dict())


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR / "static"), html=True), name="static")
