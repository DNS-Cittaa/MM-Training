"""Audio-level language identification via Whisper's built-in detector.

This runs once, right after the liveness gate, and feeds both the
non-semantic and semantic paths. It is NOT where Indic-language
refinement happens — IndicLID is a text classifier and only makes sense
once a transcript exists (backend/models/semantic/language_refine.py).
"""

from __future__ import annotations

import logging

import numpy as np

from backend.models.common.config import LanguageIdConfig
from backend.models.common.schemas import LanguageIdResult

logger = logging.getLogger(__name__)

_whisper_model = None  # lazy singleton; shared with semantic/asr.py


def get_whisper_model(model_name: str):
    global _whisper_model
    if _whisper_model is None:
        import whisper

        _whisper_model = whisper.load_model(model_name)
    return _whisper_model


def detect_language(
    samples: np.ndarray, sr: int, config: LanguageIdConfig, whisper_model_name: str = "large-v3"
) -> LanguageIdResult:
    """Runs Whisper's mel-spectrogram-based language classifier on the
    first 30s of audio (Whisper's own window for this task).
    """
    try:
        import whisper

        model = get_whisper_model(whisper_model_name)

        if sr != whisper.audio.SAMPLE_RATE:
            raise ValueError(
                f"expected {whisper.audio.SAMPLE_RATE}Hz audio, got {sr}Hz — "
                "resample before calling detect_language"
            )

        audio = whisper.pad_or_trim(samples.astype(np.float32))
        n_mels = model.dims.n_mels  # 128 for large-v3, 80 for earlier models
        mel = whisper.log_mel_spectrogram(audio, n_mels=n_mels).to(model.device)
        _, probs = model.detect_language(mel)

        language_code = max(probs, key=probs.get)
        confidence = float(probs[language_code])
    except Exception as exc:
        logger.warning("language detection failed: %s", exc)
        return LanguageIdResult(language_code=None, confidence=0.0)

    if confidence < config.min_confidence:
        return LanguageIdResult(language_code=None, confidence=confidence)

    return LanguageIdResult(language_code=language_code, confidence=confidence)
