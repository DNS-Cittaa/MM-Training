"""Assembles the 'Biomarker heads' box from the non-semantic diagram:
emotion, vocal bursts, prosody.

Only "emotion" is backed by a real pretrained classifier (emotion2vec's
native output). "Vocal bursts" has no available pretrained detector —
see BiomarkerHeadScores.vocal_bursts_available in schemas.py — so it's
an honest stub, not a fabricated score. "Prosody" isn't a separate
model at all; it's a summary of eGeMAPS features already computed in
acoustic_features.py.
"""

from __future__ import annotations

from backend.models.common.schemas import AcousticFeatureVector, BiomarkerHeadScores, EmbeddingOutput

PROSODY_SUMMARY_FEATURES = [
    "F0semitoneFrom27.5Hz_sma3nz_amean",
    "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
    "loudness_sma3_amean",
    "loudness_sma3_stddevNorm",
]


def _prosody_summary(features: AcousticFeatureVector | None) -> dict[str, float]:
    if features is None:
        return {}
    summary = {k: features.features[k] for k in PROSODY_SUMMARY_FEATURES if k in features.features}
    summary["speech_to_pause_ratio"] = features.speech_to_pause_ratio
    return summary


def build_biomarker_heads(
    embeddings: list[EmbeddingOutput], features: AcousticFeatureVector | None
) -> BiomarkerHeadScores:
    emotion2vec_result = next((e for e in embeddings if e.backbone == "emotion2vec"), None)

    emotion_label = None
    emotion_scores = None
    emotion_source = None
    if emotion2vec_result is not None and emotion2vec_result.native_emotion_label is not None:
        emotion_label = emotion2vec_result.native_emotion_label
        emotion_scores = emotion2vec_result.native_emotion_scores
        emotion_source = "emotion2vec"

    return BiomarkerHeadScores(
        emotion_label=emotion_label,
        emotion_scores=emotion_scores,
        emotion_source_backbone=emotion_source,
        vocal_bursts_available=False,
        prosody_summary=_prosody_summary(features),
    )
