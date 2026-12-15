"""Ingest gate: reject or flag audio before any feature extraction runs.

Every downstream feature (openSMILE, Kintsugi DAM) inherits noise from
bad input, so this gate is deliberately conservative. It checks:
  - minimum usable duration
  - clipping
  - estimated SNR (via VAD-derived speech/non-speech split)
  - speech-vs-music/song content (reject unstructured audio)
"""


from __future__ import annotations

import logging

import numpy as np
import soundfile as sf
import webrtcvad

from backend.models.common.config import IngestGateConfig
from backend.models.common.schemas import AudioQualityReport

logger = logging.getLogger(__name__)

_speech_classifier = None  # lazy singleton, transformers pipeline is heavy to load


def _load_speech_classifier(model_name: str):
    global _speech_classifier
    if _speech_classifier is None:
        from transformers import pipeline as hf_pipeline

        _speech_classifier = hf_pipeline("audio-classification", model=model_name)
    return _speech_classifier


def load_audio_mono16k(path: str, target_sr: int) -> tuple[np.ndarray, int]:
    """Load audio as mono float32 in [-1, 1] at target_sr."""
    samples, sr = sf.read(path, dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if sr != target_sr:
        import librosa

        samples = librosa.resample(samples, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return samples, sr


def _float_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def compute_vad_speech_mask(
    samples: np.ndarray, sr: int, frame_ms: int, aggressiveness: int
) -> np.ndarray:
    """Return a boolean mask, one entry per VAD frame, True = speech."""
    vad = webrtcvad.Vad(aggressiveness)
    pcm16 = _float_to_pcm16_bytes(samples)
    frame_len = int(sr * frame_ms / 1000)
    bytes_per_frame = frame_len * 2  # 16-bit samples
    mask = []
    for start in range(0, len(pcm16) - bytes_per_frame + 1, bytes_per_frame):
        frame = pcm16[start : start + bytes_per_frame]
        mask.append(vad.is_speech(frame, sample_rate=sr))
    return np.array(mask, dtype=bool)


def estimate_snr_db(samples: np.ndarray, speech_mask: np.ndarray, frame_len: int) -> float:
    """Rough SNR: speech-frame power vs. non-speech-frame power."""
    n_frames = len(speech_mask)
    trimmed = samples[: n_frames * frame_len]
    frames = trimmed.reshape(n_frames, frame_len)
    frame_power = np.mean(frames**2, axis=1)

    speech_power = frame_power[speech_mask]
    noise_power = frame_power[~speech_mask]

    if len(speech_power) == 0:
        return -np.inf
    if len(noise_power) == 0 or np.mean(noise_power) < 1e-12:
        return 60.0  # effectively no measurable noise floor; cap rather than divide by ~0

    snr = 10 * np.log10(np.mean(speech_power) / np.mean(noise_power))
    return float(snr)


def detect_clipping_fraction(samples: np.ndarray, threshold: float = 0.999) -> float:
    return float(np.mean(np.abs(samples) >= threshold))


def classify_speech_content(
    samples: np.ndarray, sr: int, model_name: str
) -> tuple[str | None, float | None]:
    """Return (top_label, confidence). Caller decides pass/fail.

    Takes already-decoded samples rather than a file path: the
    transformers audio-classification pipeline shells out to ffmpeg to
    decode a path internally, which isn't installed in every
    environment this runs in and is unnecessary work — audio_quality.py
    already decoded the file once via soundfile before this is called.
    """
    try:
        classifier = _load_speech_classifier(model_name)
        results = classifier({"raw": samples.astype(np.float32), "sampling_rate": sr}, top_k=5)
    except Exception as exc:  # model download / runtime failure
        logger.warning("speech-content classifier unavailable, skipping check: %s", exc)
        return None, None

    top = results[0]
    return top["label"], float(top["score"])


def run_ingest_gate(path: str, config: IngestGateConfig) -> tuple[AudioQualityReport, np.ndarray, int]:
    """Run the full data-hygiene gate.

    Returns (report, samples, sample_rate). `samples` / `sample_rate` are
    returned so downstream extractors don't have to re-load and
    re-resample the file.
    """
    reasons: list[str] = []

    samples, sr = load_audio_mono16k(path, config.target_sample_rate)
    duration_s = len(samples) / sr

    if duration_s < config.min_duration_s:
        reasons.append(
            f"duration {duration_s:.1f}s below minimum {config.min_duration_s:.1f}s"
        )

    clipping_fraction = detect_clipping_fraction(samples)
    if clipping_fraction > config.max_clipping_fraction:
        reasons.append(
            f"clipping fraction {clipping_fraction:.4f} exceeds "
            f"{config.max_clipping_fraction:.4f}"
        )

    frame_len = int(sr * config.vad_frame_ms / 1000)
    speech_mask = compute_vad_speech_mask(
        samples, sr, config.vad_frame_ms, config.vad_aggressiveness
    )
    speech_ratio = float(np.mean(speech_mask)) if len(speech_mask) else 0.0
    if speech_ratio < config.min_speech_ratio:
        reasons.append(
            f"speech ratio {speech_ratio:.3f} below minimum {config.min_speech_ratio:.3f}"
        )

    snr_db = estimate_snr_db(samples, speech_mask, frame_len) if len(speech_mask) else -np.inf
    if snr_db < config.min_snr_db:
        reasons.append(f"estimated SNR {snr_db:.1f}dB below minimum {config.min_snr_db:.1f}dB")

    speech_label, speech_confidence = None, None
    if config.speech_content_check_enabled:
        speech_label, speech_confidence = classify_speech_content(
            samples, sr, config.speech_content_model
        )
        if speech_label is not None:
            label_lower = speech_label.lower()
            is_music_or_other = any(
                keyword in label_lower for keyword in ("music", "song", "singing")
            )
            if is_music_or_other and speech_confidence >= config.min_speech_label_confidence:
                reasons.append(
                    f"content classified as '{speech_label}' "
                    f"(confidence {speech_confidence:.2f}), not structured elicited speech"
                )

    report = AudioQualityReport(
        duration_s=duration_s,
        estimated_snr_db=snr_db,
        clipping_fraction=clipping_fraction,
        speech_ratio=speech_ratio,
        speech_content_label=speech_label,
        speech_content_confidence=speech_confidence,
        passed=len(reasons) == 0,
        failure_reasons=reasons,
    )
    return report, samples, sr
