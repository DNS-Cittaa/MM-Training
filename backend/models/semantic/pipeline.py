"""Semantic (transcript) path orchestrator — diagram 3b, minus the
crisis-check/escalation stage (deferred per project decision: no
detection approach or notification channel has been specified yet, and
fabricating either for a safety-critical path would be worse than not
having it). SemanticSignals.sentiment is populated; crisis status is
simply absent — callers must treat that as "not checked," never as
"clear."

    tagged audio -> Whisper ASR -> transcript -> IndicLID refine
                                               -> transcript sentiment
                  -> SemanticSignals (feeds fusion)
"""

from __future__ import annotations

import numpy as np

from backend.models.common.config import SemanticConfig
from backend.models.common.schemas import LanguageIdResult, SemanticSignals
from backend.models.semantic.asr import transcribe
from backend.models.semantic.language_refine import refine_language
from backend.models.semantic.transcript_sentiment import analyze_sentiment


def run_semantic_path(
    samples: np.ndarray, language: LanguageIdResult, config: SemanticConfig
) -> SemanticSignals:
    transcript = transcribe(samples, language.language_code, config.whisper_model)
    if transcript is None:
        return SemanticSignals(transcript=None, sentiment=None)

    if config.indiclid_enabled:
        refined = refine_language(transcript.text, language)
        if refined.refined_by_indiclid:
            transcript.language_code = refined.language_code

    sentiment = analyze_sentiment(transcript.text, config)

    return SemanticSignals(transcript=transcript, sentiment=sentiment)
