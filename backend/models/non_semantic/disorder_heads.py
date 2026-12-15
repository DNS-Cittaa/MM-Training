"""Per-disorder heads for the audio-only phase.

Depression / anxiety: backed by the Kintsugi DAM backbone (Apache 2.0,
validated on ~35k speakers). Single-session output is in scope for
these two per the model's own design.

Bipolar-state / PTSD-hyperarousal: NO validated off-the-shelf acoustic
model exists for either. Per the architecture guardrails, these must
never make single-session claims. What's implemented here is a
deliberately simple, clearly-labeled heuristic: a composite z-score of
a handful of arousal/strain-relevant eGeMAPS features against the
user's own rolling baseline (model/baseline_store.py). It abstains
outright until enough prior sessions exist. Treat this as a scaffold
for a real model, not a validated classifier.
"""


from __future__ import annotations

import math

from backend.models.common.abstain_gate import (
    confidence_abstain_reason,
    quality_abstain_reason,
    quality_derived_confidence,
)
from backend.models.non_semantic.baseline_store import BaselineStore
from backend.models.common.config import AbstainGateConfig, IngestGateConfig, KintsugiBackboneConfig
from backend.models.non_semantic.kintsugi_backbone import run_kintsugi_dam
from backend.models.common.schemas import (
    AcousticFeatureVector,
    AudioQualityReport,
    ConfoundFlags,
    Disorder,
    DisorderScore,
)

# (feature_name -> sign): +1 means "higher than baseline contributes to
# the composite in the positive/activated direction"
BIPOLAR_ACTIVATION_FEATURES = {
    "F0semitoneFrom27.5Hz_sma3nz_amean": 1,
    "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": 1,
    "loudness_sma3_amean": 1,
    "speech_to_pause_ratio": 1,
}

PTSD_HYPERAROUSAL_FEATURES = {
    "jitterLocal_sma3nz_amean": 1,
    "shimmerLocaldB_sma3nz_amean": 1,
    "HNRdBACF_sma3nz_amean": -1,  # lower HNR (more strain) -> higher composite
    "loudness_sma3_stddevNorm": 1,
    "speech_to_pause_ratio": 1,
}


def _session_feature_dict(features: AcousticFeatureVector) -> dict[str, float]:
    return {
        **features.features,
        "speech_to_pause_ratio": features.speech_to_pause_ratio,
        "response_latency_s": features.response_latency_s,
    }


def _abort_with_abstain(disorder: Disorder, reason: str, is_adjunct_only: bool) -> DisorderScore:
    return DisorderScore(
        disorder=disorder,
        probability=None,
        raw_score=None,
        severity_level=None,
        confidence=0.0,
        abstain=True,
        abstain_reason=reason,
        is_adjunct_only=is_adjunct_only,
        confounds=[],
        model_provenance="",
    )


def build_depression_anxiety_scores(
    quality: AudioQualityReport,
    audio_path: str,
    kintsugi_config: KintsugiBackboneConfig,
    ingest_config: IngestGateConfig,
    abstain_config: AbstainGateConfig,
    confounds: ConfoundFlags,
) -> dict[Disorder, DisorderScore]:
    reason = quality_abstain_reason(quality)
    if reason is not None:
        return {
            Disorder.DEPRESSION: _abort_with_abstain(Disorder.DEPRESSION, reason, False),
            Disorder.ANXIETY: _abort_with_abstain(Disorder.ANXIETY, reason, False),
        }

    if quality.duration_s < kintsugi_config.min_duration_s:
        reason = (
            f"duration {quality.duration_s:.1f}s below Kintsugi DAM's own minimum "
            f"{kintsugi_config.min_duration_s:.1f}s"
        )
        return {
            Disorder.DEPRESSION: _abort_with_abstain(Disorder.DEPRESSION, reason, False),
            Disorder.ANXIETY: _abort_with_abstain(Disorder.ANXIETY, reason, False),
        }

    result = run_kintsugi_dam(audio_path, kintsugi_config)
    if result is None:
        reason = "Kintsugi DAM backbone unavailable/failed at inference time"
        return {
            Disorder.DEPRESSION: _abort_with_abstain(Disorder.DEPRESSION, reason, False),
            Disorder.ANXIETY: _abort_with_abstain(Disorder.ANXIETY, reason, False),
        }

    confidence = quality_derived_confidence(quality, ingest_config.min_duration_s)
    scores = {}
    for disorder, key in ((Disorder.DEPRESSION, "depression"), (Disorder.ANXIETY, "anxiety")):
        value = result.get(key)
        conf_reason = confidence_abstain_reason(confidence, abstain_config)
        if value is None or conf_reason is not None:
            scores[disorder] = _abort_with_abstain(
                disorder, conf_reason or f"Kintsugi DAM returned no '{key}' field", False
            )
            continue

        scores[disorder] = DisorderScore(
            disorder=disorder,
            probability=None,  # not yet calibrated against labeled data (Phase 7)
            raw_score=float(value) if not kintsugi_config.quantize else None,
            severity_level=int(value) if kintsugi_config.quantize else None,
            confidence=confidence,
            abstain=False,
            abstain_reason=None,
            is_adjunct_only=False,
            confounds=confounds.applicable_confounds(disorder),
            model_provenance="KintsugiHealth/dam (Apache 2.0)",
        )
    return scores


def _composite_deviation_z(
    z_scores: dict[str, float], feature_signs: dict[str, int]
) -> float | None:
    contributions = [
        sign * z_scores[feature]
        for feature, sign in feature_signs.items()
        if feature in z_scores
    ]
    if not contributions:
        return None
    return sum(contributions) / len(contributions)


def _build_baseline_deviation_head(
    disorder: Disorder,
    feature_signs: dict[str, int],
    quality: AudioQualityReport,
    features: AcousticFeatureVector,
    baseline_store: BaselineStore,
    user_id: str | None,
    ingest_config: IngestGateConfig,
    abstain_config: AbstainGateConfig,
    confounds: ConfoundFlags,
) -> DisorderScore:
    reason = quality_abstain_reason(quality)
    if reason is not None:
        return _abort_with_abstain(disorder, reason, True)

    if user_id is None:
        return _abort_with_abstain(
            disorder, "no user_id supplied; session-relative baseline requires one", True
        )

    if not baseline_store.has_sufficient_baseline(user_id):
        have = baseline_store.session_count(user_id)
        need = baseline_store.min_prior_sessions
        return _abort_with_abstain(
            disorder,
            f"insufficient session history for a baseline ({have}/{need} prior sessions on file); "
            "this head requires repeated sampling, not a single-session estimate",
            True,
        )

    session_features = _session_feature_dict(features)
    z_scores = baseline_store.compute_deviation_zscores(user_id, session_features)
    composite = _composite_deviation_z(z_scores, feature_signs)
    if composite is None:
        return _abort_with_abstain(
            disorder, "none of this head's tracked features were present in the extracted feature vector", True
        )

    confidence = quality_derived_confidence(quality, ingest_config.min_duration_s)
    conf_reason = confidence_abstain_reason(confidence, abstain_config)
    if conf_reason is not None:
        return _abort_with_abstain(disorder, conf_reason, True)

    return DisorderScore(
        disorder=disorder,
        probability=None,
        raw_score=math.tanh(composite / 3.0),  # bounded [-1, 1], NOT a probability
        severity_level=None,
        confidence=confidence,
        abstain=False,
        abstain_reason=None,
        is_adjunct_only=True,
        confounds=confounds.applicable_confounds(disorder),
        model_provenance=(
            "heuristic composite baseline-deviation z-score over eGeMAPS features; "
            "not a validated bipolar/PTSD classifier — adjunct/state signal only"
        ),
    )


def build_bipolar_state_score(
    quality: AudioQualityReport,
    features: AcousticFeatureVector,
    baseline_store: BaselineStore,
    user_id: str | None,
    ingest_config: IngestGateConfig,
    abstain_config: AbstainGateConfig,
    confounds: ConfoundFlags,
) -> DisorderScore:
    return _build_baseline_deviation_head(
        Disorder.BIPOLAR_STATE,
        BIPOLAR_ACTIVATION_FEATURES,
        quality,
        features,
        baseline_store,
        user_id,
        ingest_config,
        abstain_config,
        confounds,
    )


def build_ptsd_hyperarousal_score(
    quality: AudioQualityReport,
    features: AcousticFeatureVector,
    baseline_store: BaselineStore,
    user_id: str | None,
    ingest_config: IngestGateConfig,
    abstain_config: AbstainGateConfig,
    confounds: ConfoundFlags,
) -> DisorderScore:
    return _build_baseline_deviation_head(
        Disorder.PTSD_HYPERAROUSAL,
        PTSD_HYPERAROUSAL_FEATURES,
        quality,
        features,
        baseline_store,
        user_id,
        ingest_config,
        abstain_config,
        confounds,
    )
