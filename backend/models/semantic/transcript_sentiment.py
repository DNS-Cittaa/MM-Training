"""General-tone transcript sentiment (diagram 3b: "Transcript sentiment:
general emotional tone"). Deliberately NOT a mental-health-specific
signal — that's what the acoustic disorder heads and (eventually) a
proper linguistic-risk pipeline are for. This is coarse valence only.

Default model (cardiffnlp/twitter-xlm-roberta-base-sentiment) covers 8
languages including Hindi and is documented to generalize somewhat
beyond those — a reasonable first pass for Indic-language content, not
a validated fit for this project's specific speech domain yet.
"""

from __future__ import annotations

import logging

from backend.models.common.config import SemanticConfig
from backend.models.common.schemas import SentimentResult

logger = logging.getLogger(__name__)

_sentiment_pipeline = None


def _get_sentiment_pipeline(model_name: str):
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        from transformers import pipeline as hf_pipeline

        _sentiment_pipeline = hf_pipeline("sentiment-analysis", model=model_name)
    return _sentiment_pipeline


def analyze_sentiment(transcript_text: str, config: SemanticConfig) -> SentimentResult | None:
    if not transcript_text.strip():
        return None

    try:
        pipeline = _get_sentiment_pipeline(config.sentiment_model)
        # truncation=True alone isn't sufficient for this tokenizer — it
        # still overflows past the model's 512-token position embedding
        # limit on real (multi-minute-session) transcripts without an
        # explicit max_length. This means only the first ~512 tokens of
        # a long transcript are analyzed; a full-session sentiment signal
        # would need chunking + aggregation, not done here.
        result = pipeline(transcript_text, truncation=True, max_length=512)[0]
    except Exception as exc:
        logger.warning("transcript sentiment analysis failed: %s", exc)
        return None

    return SentimentResult(
        label=result["label"], score=float(result["score"]), model_provenance=config.sentiment_model
    )
