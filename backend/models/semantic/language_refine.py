"""IndicLID-based refinement of the transcript's language/script.

IndicLID is a TEXT classifier (native-script and romanized Indian
text) — it cannot run on raw audio, which is why it sits here in the
semantic path rather than at the audio-level language-ID stage
(backend/models/common/language_id.py handles that with Whisper's own detector).

Setup prerequisite this wrapper does NOT automate: unlike the
Hugging-Face-hosted models elsewhere in this pipeline, AI4Bharat/IndicLID
is a plain GitHub repo (MIT license) with no huggingface_hub-based
snapshot download. You must clone https://github.com/AI4Bharat/IndicLID,
follow its README to download the IndicLID-FTN/FTR/BERT weight files,
and put the repo on PYTHONPATH before this module's `IndicLID` import
will resolve. This wrapper is built from the class's documented method
signatures (predict/batch_predict), not a live call — confirm against
the actual repo once it's set up.
"""

from __future__ import annotations

import logging

from backend.models.common.schemas import LanguageIdResult

logger = logging.getLogger(__name__)

_indiclid_model = None


def _get_indiclid_model():
    global _indiclid_model
    if _indiclid_model is None:
        from ai4bharat.IndicLID import IndicLID  # requires manual repo setup, see module docstring

        _indiclid_model = IndicLID()
    return _indiclid_model


def refine_language(transcript_text: str, fallback: LanguageIdResult) -> LanguageIdResult:
    """Returns `fallback` unchanged if IndicLID isn't available/fails —
    this is a refinement pass, not a required stage."""
    if not transcript_text.strip():
        return fallback

    try:
        model = _get_indiclid_model()
        results = model.batch_predict([transcript_text], batch_size=1)
        _, language_code, confidence, _ = results[0]
    except Exception as exc:
        logger.info("IndicLID refinement unavailable, keeping audio-level language tag: %s", exc)
        return fallback

    return LanguageIdResult(
        language_code=language_code, confidence=float(confidence), refined_by_indiclid=True
    )
