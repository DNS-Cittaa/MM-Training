"""Whisper ASR — transcribes the tagged audio per the language identified
in the top-level pipeline's language-ID stage (diagram 3b: "Whisper ASR:
transcribes per language tag").

Shares the loaded Whisper model with backend/models/common/language_id.py rather
than loading it twice.
"""

from __future__ import annotations

import logging

import numpy as np

from backend.models.common.language_id import get_whisper_model
from backend.models.common.schemas import TranscriptResult

logger = logging.getLogger(__name__)


def transcribe(
    samples: np.ndarray, language_code: str | None, whisper_model_name: str = "large-v3"
) -> TranscriptResult | None:
    """language_code=None lets Whisper auto-detect per-segment rather than
    forcing a language — used when the upstream language-ID stage's
    confidence was below threshold.
    """
    try:
        model = get_whisper_model(whisper_model_name)
        result = model.transcribe(samples.astype(np.float32), language=language_code)
    except Exception as exc:
        logger.warning("ASR transcription failed: %s", exc)
        return None

    return TranscriptResult(
        text=result.get("text", "").strip(),
        language_code=result.get("language", language_code),
        asr_model_provenance=f"Whisper {whisper_model_name}",
    )
