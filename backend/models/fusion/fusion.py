"""Fusion & report — diagram 1 stage 4 / diagram 3b "Weighted report:
acoustic primary, sentiment boost".

Crisis override is NOT implemented (crisis-check itself is deferred —
see backend/models/semantic/pipeline.py). This fusion stage only ever nudges the
acoustic-primary scores with transcript sentiment; it cannot escalate
anything.
"""

from __future__ import annotations

import dataclasses

from backend.models.common.config import FusionConfig
from backend.models.common.schemas import Disorder, DisorderScore, NonSemanticSignals, SemanticSignals

# Sentiment labels that plausibly corroborate elevated depression/anxiety
# risk when boosting the acoustic-primary score. Deliberately narrow and
# one-directional: sentiment can nudge risk up, never down — absence of
# negative sentiment is not evidence of wellness.
NEGATIVE_SENTIMENT_LABELS = {"negative"}


def _sentiment_boost(sentiment_label: str | None, weight: float) -> float:
    if sentiment_label is None:
        return 0.0
    return weight if sentiment_label.lower() in NEGATIVE_SENTIMENT_LABELS else 0.0


def fuse_scores(
    non_semantic: NonSemanticSignals | None,
    semantic: SemanticSignals | None,
    config: FusionConfig,
) -> dict[Disorder, DisorderScore]:
    if non_semantic is None:
        return {}

    sentiment_label = semantic.sentiment.label if (semantic and semantic.sentiment) else None
    boost = _sentiment_boost(sentiment_label, config.sentiment_weight)

    fused = {}
    for disorder, score in non_semantic.disorder_scores.items():
        if score.abstain:
            fused[disorder] = score
            continue

        if score.raw_score is None:
            # Kintsugi's default quantize=True mode only gives a discrete
            # severity_level (0..2/0..3) — there's no principled way to
            # numerically fold a continuous sentiment nudge into a bucket
            # boundary, so we don't fabricate one. Surface the boost as a
            # note instead of silently dropping it or silently applying it.
            note = (
                f"; sentiment corroboration ({sentiment_label}) available but not "
                "numerically fused into quantized severity_level"
                if boost > 0
                else ""
            )
            fused[disorder] = dataclasses.replace(
                score, model_provenance=score.model_provenance + note
            )
            continue

        # Acoustic primary: scale the existing raw_score by its weight and
        # add the sentiment boost, re-bounded to [-1, 1]. This is a
        # deliberately simple placeholder weighting (see FusionConfig
        # docstring) pending calibration against labeled data.
        boosted_raw = max(-1.0, min(1.0, score.raw_score * config.acoustic_weight + boost))
        fused[disorder] = dataclasses.replace(
            score,
            raw_score=boosted_raw,
            model_provenance=score.model_provenance + " + sentiment-boosted fusion",
        )
    return fused
