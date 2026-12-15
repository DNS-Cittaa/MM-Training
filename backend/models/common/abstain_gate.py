"""Shared abstain logic. Every head funnels through here so "insufficient
signal" is decided the same way everywhere rather than reimplemented per
head with subtly different thresholds.
"""


from __future__ import annotations

from backend.models.common.config import AbstainGateConfig
from backend.models.common.schemas import AudioQualityReport


def quality_abstain_reason(quality: AudioQualityReport) -> str | None:
    if not quality.passed:
        return "audio quality gate failed: " + "; ".join(quality.failure_reasons)
    return None


def confidence_abstain_reason(confidence: float, config: AbstainGateConfig) -> str | None:
    if confidence < config.min_confidence:
        return f"calibrated confidence {confidence:.2f} below minimum {config.min_confidence:.2f}"
    return None


def quality_derived_confidence(quality: AudioQualityReport, ingest_min_duration_s: float) -> float:
    """Heuristic confidence proxy from audio quality margins, used until
    a proper calibration model exists (Phase 7). Bounded [0, 1].

    This is NOT a substitute for calibration against labeled data — it
    only reflects how comfortably the clip clears the ingest thresholds,
    not how reliable the disorder prediction itself is.
    """
    duration_margin = min(1.0, quality.duration_s / max(ingest_min_duration_s, 1e-6) - 1.0)
    duration_component = max(0.0, min(1.0, duration_margin))

    snr_component = max(0.0, min(1.0, (quality.estimated_snr_db - 10.0) / 20.0))
    speech_ratio_component = max(0.0, min(1.0, quality.speech_ratio))

    return float(
        0.3 * duration_component + 0.4 * snr_component + 0.3 * speech_ratio_component
    )
