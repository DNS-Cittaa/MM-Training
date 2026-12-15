"""The report template: the single place that defines what a Vocal
Biomarker report contains and in what order.

This exists so the report's structure is a documented, typed object —
not an ad-hoc dict assembled inline wherever a request happens to need
one. server.py calls `build_report(...)` with the raw outputs of each
pipeline stage and gets back a `ReportTemplate`; nothing else in this
codebase should construct a report response by hand.

Three tiers of honesty, kept visually and structurally distinct:
  1. `clinical`   — directly from the Kintsugi backbone's real output
                     (continuous score + its own official severity bucket).
  2. `indicators`  — heuristic acoustic-derived percentages (Stress,
                     Mood Stability, Emotional Valence, Cognitive Load,
                     Fatigue). NOT validated constructs — simple,
                     documented formulas over real acoustic measurements,
                     analogous to vocal_energy/pitch_variability/speech_pace's
                     existing "illustrative, not validated" framing.
  3. `acoustic_features` — raw measured numbers (Hz, %, counts), no
                     interpretation at all.

Deliberately NOT included, unlike some similar tools: a per-session
"sensitivity/specificity" figure. Those are population-level validation
statistics from a study, not something that varies per recording — see
frontend/README.md for why faking one would be dishonest.

No model name (Kintsugi, Whisper, eGeMAPS, emotion2vec, AASIST, ...)
belongs anywhere in a ReportTemplate's fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

DISCLAIMER = (
    "This tool provides a wellness screening signal only and is not a diagnostic "
    "or medical device. If you are concerned about your mental health, please "
    "speak with a licensed professional. If you are in crisis, contact your "
    "local emergency services or a crisis helpline immediately."
)

# Kintsugi DAM's own documented severity buckets (see
# non_semantic/disorder_heads.py) — the ONE set of thresholds here that
# come from the backbone itself, not something we invented.
DEPRESSION_CLASSIFICATIONS = {0: "None", 1: "Mild-Moderate", 2: "Severe"}
ANXIETY_CLASSIFICATIONS = {0: "None", 1: "Mild", 2: "Moderate", 3: "Severe"}
DEPRESSION_LABELS = {0: "Within typical range", 1: "Mild elevation", 2: "Significant elevation"}
ANXIETY_LABELS = {0: "Within typical range", 1: "Mild elevation", 2: "Moderate elevation", 3: "Significant elevation"}
DEPRESSION_GAUGE_PCT = {0: 20, 1: 55, 2: 90}
ANXIETY_GAUGE_PCT = {0: 15, 1: 40, 2: 65, 3: 90}
DESCRIPTIVE_GAUGE_PCT = {"Low": 28, "Typical": 58, "High": 88}


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def _scale(value: float, low: float, high: float) -> float:
    """Linear-map value from [low, high] to [0, 100], clamped."""
    if high == low:
        return 50.0
    return _clamp((value - low) / (high - low) * 100.0)


@dataclass
class SessionInfo:
    analyzed_at: str  # ISO 8601, UTC
    duration_s: float
    audio_quality_label: str  # plain-language, e.g. "Clear audio"
    audio_quality_score: int  # 0-100, derived from SNR/clipping/speech-ratio


@dataclass
class QualityChecks:
    """Pass/fail-adjacent signals the pipeline already computes as part
    of the ingest/liveness gates, surfaced here as transparency rather
    than silently discarded once the gate itself passes."""

    audio_authenticity_pct: int | None  # 100 = confidently genuine/live audio
    detected_language: str | None  # plain-language name, e.g. "English"
    detected_language_confidence: float | None  # 0-1
    content_type_label: str | None  # e.g. "Speech"
    content_type_confidence: float | None  # 0-1


@dataclass
class VoiceToneCard:
    """emotion2vec's own native emotion classifier — a second, independent
    read of emotional tone from the raw voice signal itself, separate
    from the transcript-sentiment-derived 'Emotional Valence' indicator.
    Real model output, not a heuristic formula."""

    label: str
    confidence: float  # 0-1, the model's own top-class score
    top_scores: list[tuple[str, float]]  # up to 3, (label, 0-1 score)


@dataclass
class ClinicalCard:
    key: str  # "depression", "anxiety"
    label: str
    score: float | None  # Kintsugi's raw continuous output — real, not fabricated
    classification: str  # Kintsugi's own official bucket ("None"/"Mild"/...)
    plain_label: str  # friendly phrasing for the narrative summary
    confidence: float | None  # audio-quality-derived measurement confidence, 0-1
    tone: str
    gauge_pct: int


@dataclass
class IndicatorCard:
    key: str
    label: str
    value_pct: int  # 0-100
    tone: str


@dataclass
class AcousticFeature:
    key: str
    label: str
    value: str  # pre-formatted, unit included ("135.9 Hz", "4.02%")


@dataclass
class RadarPoint:
    label: str
    concern_pct: int  # 0-100, higher = more concerning — a single consistent
    # convention across all axes, so "Mood Stability" and "Emotional Valence"
    # are stored here as (100 - their own 0-100 "goodness" scale).


@dataclass
class Recommendations:
    message: str
    actions: list[str]
    follow_up_days: int


@dataclass
class LanguagePatterns:
    negative_words: list[tuple[str, int]] = field(default_factory=list)
    positive_words: list[tuple[str, int]] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.negative_words and not self.positive_words


@dataclass
class ReportTemplate:
    status: str  # "ok" | "insufficient_signal" | "rejected" | "error"
    reason: str | None = None

    session: SessionInfo | None = None
    quality_checks: QualityChecks | None = None
    overall_score: int | None = None  # 0-100 composite, illustrative
    summary: str | None = None
    clinical: list[ClinicalCard] = field(default_factory=list)
    voice_tone: VoiceToneCard | None = None
    indicators: list[IndicatorCard] = field(default_factory=list)
    radar: list[RadarPoint] = field(default_factory=list)
    acoustic_features: list[AcousticFeature] = field(default_factory=list)
    language_patterns: LanguagePatterns | None = None
    recommendations: Recommendations | None = None
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict:
        """JSON-serializable dict with keys in the template's documented
        section order — app.js renders sections in this same order."""
        out: dict = {"status": self.status}
        if self.reason is not None:
            out["reason"] = self.reason
        if self.status != "ok":
            return out

        out["session"] = (
            {
                "analyzed_at": self.session.analyzed_at,
                "duration_s": self.session.duration_s,
                "audio_quality_label": self.session.audio_quality_label,
                "audio_quality_score": self.session.audio_quality_score,
            }
            if self.session
            else None
        )
        out["quality_checks"] = (
            {
                "audio_authenticity_pct": self.quality_checks.audio_authenticity_pct,
                "detected_language": self.quality_checks.detected_language,
                "detected_language_confidence": self.quality_checks.detected_language_confidence,
                "content_type_label": self.quality_checks.content_type_label,
                "content_type_confidence": self.quality_checks.content_type_confidence,
            }
            if self.quality_checks
            else None
        )
        out["overall_score"] = self.overall_score
        out["summary"] = self.summary
        out["clinical"] = {
            card.key: {
                "label": card.label,
                "score": card.score,
                "classification": card.classification,
                "plain_label": card.plain_label,
                "confidence": card.confidence,
                "tone": card.tone,
                "gauge_pct": card.gauge_pct,
            }
            for card in self.clinical
        }
        out["voice_tone"] = (
            {
                "label": self.voice_tone.label,
                "confidence": self.voice_tone.confidence,
                "top_scores": self.voice_tone.top_scores,
            }
            if self.voice_tone
            else None
        )
        out["indicators"] = {
            card.key: {"label": card.label, "value_pct": card.value_pct, "tone": card.tone}
            for card in self.indicators
        }
        out["radar"] = [{"label": p.label, "concern_pct": p.concern_pct} for p in self.radar]
        out["acoustic_features"] = [{"key": f.key, "label": f.label, "value": f.value} for f in self.acoustic_features]
        out["language_patterns"] = (
            None
            if self.language_patterns is None or self.language_patterns.is_empty()
            else {
                "negative_words": self.language_patterns.negative_words,
                "positive_words": self.language_patterns.positive_words,
            }
        )
        out["recommendations"] = (
            {
                "message": self.recommendations.message,
                "actions": self.recommendations.actions,
                "follow_up_days": self.recommendations.follow_up_days,
            }
            if self.recommendations
            else None
        )
        out["disclaimer"] = self.disclaimer
        return out


def _tone_for_level(level: int, max_level: int) -> str:
    if level <= 0:
        return "good"
    if level >= max_level:
        return "high"
    return "elevated"


def _tone_for_pct(pct: float, invert: bool = False) -> str:
    """invert=True means higher pct is BETTER (e.g. mood stability);
    invert=False means higher pct is more concerning (e.g. stress)."""
    concern = (100 - pct) if invert else pct
    if concern < 35:
        return "good"
    if concern < 65:
        return "elevated"
    return "high"


def _clean_emotion_label(label: str) -> str:
    """emotion2vec's native labels are "<chinese>/<english>" pairs (e.g.
    "生气/angry") plus a bare "<unk>" catch-all — keep only the English
    half, or a plain-language stand-in for the catch-all."""
    if label in ("<unk>", "other", "其他/other"):
        return "Unclear"
    if "/" in label:
        label = label.rsplit("/", 1)[-1]
    return label.title()


def _audio_quality_label(estimated_snr_db: float) -> str:
    if estimated_snr_db >= 20:
        return "Clear audio"
    if estimated_snr_db >= 10:
        return "Usable audio"
    return "Noisy audio"


def _audio_quality_score(estimated_snr_db: float, clipping_fraction: float, speech_ratio: float) -> int:
    """0-100, built from real measured quantities (SNR, clipping,
    speech ratio) via a hand-picked scoring curve — the curve itself is
    illustrative, but the inputs are the actual quality-gate measurements,
    not invented ones."""
    snr_component = _scale(estimated_snr_db, 0, 30) * 0.6
    clipping_component = _scale(1 - clipping_fraction, 0.9, 1.0) * 0.15
    speech_component = _scale(speech_ratio, 0.1, 0.9) * 0.25
    return round(_clamp(snr_component + clipping_component + speech_component))


def _build_summary(
    depression: ClinicalCard | None,
    anxiety: ClinicalCard | None,
    emotional_valence_pct: int | None,
    language_patterns: LanguagePatterns | None,
    pace_feature_label: str | None,
    voice_tone: VoiceToneCard | None = None,
) -> str:
    clauses = []
    if depression:
        clauses.append(f"your vocal mood signal came back {depression.plain_label.lower()}")
    if anxiety:
        clauses.append(f"your vocal anxiety signal came back {anxiety.plain_label.lower()}")
    if emotional_valence_pct is not None:
        tone_word = "positive" if emotional_valence_pct >= 60 else "negative" if emotional_valence_pct <= 40 else "neutral"
        clauses.append(f"your overall speech tone leaned {tone_word}")

    if not clauses:
        return "We processed your recording, but couldn't extract a full biomarker readout from it."

    body = clauses[0] if len(clauses) == 1 else ", ".join(clauses[:-1]) + ", and " + clauses[-1]
    sentences = [f"Based on this recording, {body}."]

    if voice_tone is not None:
        sentences.append(
            f"Independently, the way you sounded — separate from what you said — read as {voice_tone.label.lower()}."
        )

    if language_patterns and not language_patterns.is_empty():
        if language_patterns.negative_words and language_patterns.positive_words:
            top_neg = language_patterns.negative_words[0][0]
            top_pos = language_patterns.positive_words[0][0]
            sentences.append(
                f"Your words touched on both heavier themes (like “{top_neg}”) and lighter ones (like “{top_pos}”)."
            )
        elif language_patterns.negative_words:
            sentences.append(f"A few heavier-toned words stood out, including “{language_patterns.negative_words[0][0]}”.")
        elif language_patterns.positive_words:
            sentences.append(f"A few lighter-toned words stood out, including “{language_patterns.positive_words[0][0]}”.")

    if pace_feature_label and pace_feature_label != "Typical":
        sentences.append(f"Your speech pace was {pace_feature_label.lower()} relative to typical conversational speech.")

    return " ".join(sentences)


def _build_recommendations(depression_level: int | None, anxiety_level: int | None) -> Recommendations:
    max_level = max(depression_level or 0, anxiety_level or 0)
    # Anxiety's scale (0-3) and depression's (0-2) aren't directly
    # comparable numbers, but anxiety_level >= 2 and depression_level >= 2
    # both represent that disorder's own "significant" bucket, so treating
    # them as equivalent severity tiers here is a reasonable simplification.
    significant = (depression_level or 0) >= 2 or (anxiety_level or 0) >= 2
    mild = not significant and ((depression_level or 0) >= 1 or (anxiety_level or 0) >= 1)

    if significant:
        return Recommendations(
            message="Some signals in this recording were more elevated than typical. This is a screening signal, not a diagnosis — consider discussing it with a licensed mental health professional.",
            actions=[
                "Consider speaking with a licensed mental health professional",
                "Mention these results if you do seek support — they're a starting point for a conversation, not a diagnosis",
            ],
            follow_up_days=7,
        )
    if mild:
        return Recommendations(
            message="A few signals showed mild elevation. Keep an eye on how you're feeling, and consider checking in again soon.",
            actions=[
                "Keep track of how you're feeling day to day",
                "Reach out to someone you trust if things feel harder than usual",
            ],
            follow_up_days=14,
        )
    return Recommendations(
        message="Your vocal biomarkers are within the typical range. Continue maintaining your wellness routine.",
        actions=[
            "Keep up your current wellness habits",
            "Stay hydrated and maintain a regular routine",
        ],
        follow_up_days=30,
    )


def build_report(
    *,
    duration_s: float,
    estimated_snr_db: float,
    clipping_fraction: float,
    speech_ratio: float,
    depression_level: int | None,
    depression_score: float | None,
    anxiety_level: int | None,
    anxiety_score: float | None,
    measurement_confidence: float | None,
    vocal_energy_label: str | None,
    pitch_variability_label: str | None,
    emotional_tone_label: str | None,
    emotional_tone_confidence: float | None,
    pitch_mean_hz: float | None,
    pitch_stddev_hz: float | None,
    pitch_min_hz: float | None,
    pitch_max_hz: float | None,
    jitter_pct: float | None,
    shimmer_db: float | None,
    speech_rate_per_s: float | None,
    spectral_centroid_hz: float | None,
    zero_crossing_rate: float | None,
    num_pauses: int | None,
    mean_pause_duration_s: float | None,
    speech_used_s: float | None,
    negative_words: list[tuple[str, int]],
    positive_words: list[tuple[str, int]],
    audio_authenticity_pct: int | None = None,
    detected_language: str | None = None,
    detected_language_confidence: float | None = None,
    content_type_label: str | None = None,
    content_type_confidence: float | None = None,
    response_latency_s: float | None = None,
    speech_to_pause_ratio: float | None = None,
    hnr_db: float | None = None,
    formant_f1_hz: float | None = None,
    formant_f2_hz: float | None = None,
    formant_f3_hz: float | None = None,
    loudness_dynamic_range: float | None = None,
    spectral_slope_low: float | None = None,
    spectral_slope_mid: float | None = None,
    voice_tone_label: str | None = None,
    voice_tone_confidence: float | None = None,
    voice_tone_scores: dict[str, float] | None = None,
) -> ReportTemplate:
    """Assemble a ReportTemplate from the raw values each pipeline stage
    produced. Every argument is optional/nullable because any given
    stage may have failed without aborting the whole request — a
    partial report is better than none."""

    clinical: list[ClinicalCard] = []
    depression_card = anxiety_card = None
    if depression_level is not None:
        depression_card = ClinicalCard(
            key="depression",
            label="Depression",
            score=round(depression_score, 4) if depression_score is not None else None,
            classification=DEPRESSION_CLASSIFICATIONS.get(depression_level, "Unavailable"),
            plain_label=DEPRESSION_LABELS.get(depression_level, "Unavailable"),
            confidence=round(measurement_confidence, 2) if measurement_confidence is not None else None,
            tone=_tone_for_level(depression_level, 2),
            gauge_pct=DEPRESSION_GAUGE_PCT.get(depression_level, 50),
        )
        clinical.append(depression_card)
    if anxiety_level is not None:
        anxiety_card = ClinicalCard(
            key="anxiety",
            label="Anxiety",
            score=round(anxiety_score, 4) if anxiety_score is not None else None,
            classification=ANXIETY_CLASSIFICATIONS.get(anxiety_level, "Unavailable"),
            plain_label=ANXIETY_LABELS.get(anxiety_level, "Unavailable"),
            confidence=round(measurement_confidence, 2) if measurement_confidence is not None else None,
            tone=_tone_for_level(anxiety_level, 3),
            gauge_pct=ANXIETY_GAUGE_PCT.get(anxiety_level, 50),
        )
        clinical.append(anxiety_card)

    # --- heuristic indicators (illustrative, not validated constructs) ---
    pitch_var_pct = DESCRIPTIVE_GAUGE_PCT.get(pitch_variability_label, 50)
    energy_pct = DESCRIPTIVE_GAUGE_PCT.get(vocal_energy_label, 50)
    pace_scaled_pct = _scale(speech_rate_per_s, 2, 10) if speech_rate_per_s is not None else 50

    stress_pct = round((pitch_var_pct + energy_pct + pace_scaled_pct) / 3)
    mood_stability_pct = round(_clamp(100 - pitch_var_pct * 0.6 - max(0, stress_pct - 50) * 0.4))
    pause_rate = (num_pauses / (speech_used_s / 60)) if num_pauses is not None and speech_used_s else 0
    cognitive_load_pct = round(_scale(pause_rate, 2, 20) * 0.6 + _scale(mean_pause_duration_s or 0, 0.2, 1.5) * 0.4)
    jitter_shimmer_component = _scale((jitter_pct or 0), 0, 8) * 0.5 + _scale(abs(shimmer_db or 0), 0, 6) * 0.5
    fatigue_pct = round(_clamp((100 - energy_pct) * 0.5 + (100 - pitch_var_pct) * 0.3 + jitter_shimmer_component * 0.2))

    if emotional_tone_label is not None and emotional_tone_confidence is not None:
        if emotional_tone_label == "Positive":
            emotional_valence_pct = round(50 + emotional_tone_confidence * 50)
        elif emotional_tone_label == "Negative":
            emotional_valence_pct = round(50 - emotional_tone_confidence * 50)
        else:
            emotional_valence_pct = 50
    else:
        emotional_valence_pct = None

    indicators: list[IndicatorCard] = [
        IndicatorCard(key="stress", label="Stress", value_pct=stress_pct, tone=_tone_for_pct(stress_pct)),
        IndicatorCard(key="mood_stability", label="Mood Stability", value_pct=mood_stability_pct, tone=_tone_for_pct(mood_stability_pct, invert=True)),
        IndicatorCard(key="cognitive_load", label="Cognitive Load", value_pct=cognitive_load_pct, tone=_tone_for_pct(cognitive_load_pct)),
        IndicatorCard(key="fatigue", label="Fatigue", value_pct=fatigue_pct, tone=_tone_for_pct(fatigue_pct)),
    ]
    if emotional_valence_pct is not None:
        indicators.insert(
            2,
            IndicatorCard(key="emotional_valence", label="Emotional Valence", value_pct=emotional_valence_pct, tone=_tone_for_pct(emotional_valence_pct, invert=True)),
        )

    radar = [
        RadarPoint(label="Depression", concern_pct=depression_card.gauge_pct if depression_card else 0),
        RadarPoint(label="Anxiety", concern_pct=anxiety_card.gauge_pct if anxiety_card else 0),
        RadarPoint(label="Stress", concern_pct=stress_pct),
        RadarPoint(label="Cognitive Load", concern_pct=cognitive_load_pct),
        RadarPoint(label="Fatigue", concern_pct=fatigue_pct),
        RadarPoint(label="Mood Stability", concern_pct=round(100 - mood_stability_pct)),
        RadarPoint(label="Emotional Valence", concern_pct=round(100 - emotional_valence_pct) if emotional_valence_pct is not None else 50),
    ]

    acoustic_features: list[AcousticFeature] = []

    def _add(key: str, label: str, value, fmt: str) -> None:
        if value is not None:
            acoustic_features.append(AcousticFeature(key=key, label=label, value=fmt.format(value)))

    _add("pitch_mean", "Pitch Mean", pitch_mean_hz, "{:.1f} Hz")
    _add("pitch_variability_hz", "Pitch Variability", pitch_stddev_hz, "{:.1f} Hz")
    if pitch_min_hz is not None and pitch_max_hz is not None:
        acoustic_features.append(AcousticFeature(key="pitch_range", label="Pitch Range", value=f"{pitch_min_hz:.1f}–{pitch_max_hz:.1f} Hz"))
    _add("jitter", "Jitter", jitter_pct, "{:.2f}%")
    _add("shimmer", "Shimmer", shimmer_db, "{:.2f} dB")
    _add("speech_rate", "Speech Rate", speech_rate_per_s, "{:.1f}/s")
    _add("pause_count", "Pause Count", num_pauses, "{:.0f}")
    _add("avg_pause", "Avg Pause", mean_pause_duration_s, "{:.2f}s")
    _add("spectral_centroid", "Spectral Centroid", spectral_centroid_hz, "{:.0f} Hz")
    _add("zero_cross_rate", "Zero Cross Rate", zero_crossing_rate, "{:.3f}")
    _add("speech_used", "Speech Used", speech_used_s, "{:.1f}s")
    _add("response_latency", "Response Latency", response_latency_s, "{:.2f}s")
    if speech_to_pause_ratio is not None and speech_to_pause_ratio != float("inf"):
        _add("speech_to_pause_ratio", "Speech:Pause Ratio", speech_to_pause_ratio, "{:.1f}:1")
    _add("hnr", "Harmonics-to-Noise", hnr_db, "{:.1f} dB")
    _add("formant_f1", "Formant F1", formant_f1_hz, "{:.0f} Hz")
    _add("formant_f2", "Formant F2", formant_f2_hz, "{:.0f} Hz")
    _add("formant_f3", "Formant F3", formant_f3_hz, "{:.0f} Hz")
    _add("loudness_range", "Loudness Dynamic Range", loudness_dynamic_range, "{:.2f}")
    _add("spectral_slope_low", "Spectral Slope (0-500Hz)", spectral_slope_low, "{:.2f}")
    _add("spectral_slope_mid", "Spectral Slope (500-1500Hz)", spectral_slope_mid, "{:.2f}")

    language_patterns = LanguagePatterns(negative_words=negative_words, positive_words=positive_words)

    quality_checks = QualityChecks(
        audio_authenticity_pct=audio_authenticity_pct,
        detected_language=detected_language,
        detected_language_confidence=round(detected_language_confidence, 2) if detected_language_confidence is not None else None,
        content_type_label=content_type_label.title() if content_type_label else None,
        content_type_confidence=round(content_type_confidence, 2) if content_type_confidence is not None else None,
    )

    voice_tone = None
    if voice_tone_label is not None and voice_tone_confidence is not None:
        top_scores = sorted((voice_tone_scores or {}).items(), key=lambda kv: kv[1], reverse=True)[:3]
        voice_tone = VoiceToneCard(
            label=_clean_emotion_label(voice_tone_label),
            confidence=round(voice_tone_confidence, 2),
            top_scores=[(_clean_emotion_label(label), round(score, 2)) for label, score in top_scores],
        )

    # --- overall composite score (illustrative) ---
    depression_component = (2 - (depression_level or 0)) / 2 * 100
    anxiety_component = (3 - (anxiety_level or 0)) / 3 * 100
    heuristic_component = (
        (100 - stress_pct) + mood_stability_pct + (100 - cognitive_load_pct) + (100 - fatigue_pct)
    ) / 4
    valence_term = emotional_valence_pct if emotional_valence_pct is not None else 50
    overall_score = round(
        _clamp(depression_component * 0.25 + anxiety_component * 0.25 + valence_term * 0.2 + heuristic_component * 0.3)
    )

    audio_quality_score = _audio_quality_score(estimated_snr_db, clipping_fraction, speech_ratio)

    return ReportTemplate(
        status="ok",
        session=SessionInfo(
            analyzed_at=datetime.now(timezone.utc).isoformat(),
            duration_s=round(duration_s, 1),
            audio_quality_label=_audio_quality_label(estimated_snr_db),
            audio_quality_score=audio_quality_score,
        ),
        quality_checks=quality_checks,
        overall_score=overall_score,
        summary=_build_summary(
            depression_card, anxiety_card, emotional_valence_pct, language_patterns,
            pace_feature_label="High" if pace_scaled_pct > 80 else "Low" if pace_scaled_pct < 20 else "Typical",
            voice_tone=voice_tone,
        ),
        clinical=clinical,
        voice_tone=voice_tone,
        indicators=indicators,
        radar=radar,
        acoustic_features=acoustic_features,
        language_patterns=language_patterns,
        recommendations=_build_recommendations(depression_level, anxiety_level),
    )
