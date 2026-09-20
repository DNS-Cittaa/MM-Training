"""Typed data structures shared across the acoustic pipeline."""


from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Disorder(str, Enum):
    DEPRESSION = "depression"
    ANXIETY = "anxiety"
    BIPOLAR_STATE = "bipolar_state"
    PTSD_HYPERAROUSAL = "ptsd_hyperarousal"


@dataclass
class AudioQualityReport:
    duration_s: float
    estimated_snr_db: float
    clipping_fraction: float
    speech_ratio: float
    speech_content_label: str | None
    speech_content_confidence: float | None
    passed: bool
    failure_reasons: list[str] = field(default_factory=list)


@dataclass
class LivenessReport:
    spoof_probability: float | None
    """None if the liveness gate itself failed to run (e.g. model
    unavailable) — caller must treat that as fail-closed, not as
    'bonafide by default'."""

    is_spoofed: bool
    passed: bool
    """False if is_spoofed, OR if the gate could not run at all
    (fail-closed: an audio path we can't verify is not one we score)."""

    failure_reason: str | None = None
    model_provenance: str = "AASIST3"


@dataclass
class LanguageIdResult:
    language_code: str | None
    """BCP-47-ish code from Whisper's audio-level detector, e.g. 'hi',
    'en'. None if detection failed or confidence was below threshold."""

    confidence: float
    refined_by_indiclid: bool = False
    """Set True once the semantic path's IndicLID pass has run on the
    transcript and possibly overridden this tag."""


@dataclass
class EmbeddingOutput:
    backbone: str  # "emotion2vec" | "trillsson"
    embedding: list[float] | None
    """None if this backbone wasn't run or failed — never zero-filled,
    so callers can't mistake a missing embedding for a real one."""

    native_emotion_label: str | None = None
    """emotion2vec ships its own 9-class emotion output alongside the
    embedding; TRILLsson does not natively classify anything."""

    native_emotion_scores: dict[str, float] | None = None


@dataclass
class BiomarkerHeadScores:
    emotion_label: str | None
    emotion_scores: dict[str, float] | None
    emotion_source_backbone: str | None
    """Which embedding backbone produced the emotion result, so the two
    can be compared side by side rather than silently picking one."""

    vocal_bursts_available: bool
    """Always False for now — no pretrained vocal-burst (laughter/cry/
    sigh) classifier is wired in. This field exists so the eventual
    trained probe has a slot without another schema migration."""

    prosody_summary: dict[str, float]
    """Not a separate model — a thin summary of the eGeMAPS prosodic
    features already computed in acoustic_features.py (F0 mean/SD,
    loudness mean/SD), surfaced here for symmetry with the other heads."""


@dataclass
class NonSemanticSignals:
    features: AcousticFeatureVector | None
    disorder_scores: dict[str, "DisorderScore"]
    embeddings: list[EmbeddingOutput]
    biomarkers: BiomarkerHeadScores | None


@dataclass
class TranscriptResult:
    text: str
    language_code: str | None
    asr_model_provenance: str = "Whisper large-v3"


@dataclass
class SentimentResult:
    label: str | None
    score: float | None
    """Probability of `label` under the sentiment model. None if the
    model failed to run."""

    model_provenance: str = ""


@dataclass
class SemanticSignals:
    transcript: TranscriptResult | None
    sentiment: SentimentResult | None
    # Crisis detection intentionally omitted — deferred, see
    # SemanticConfig docstring. Do not infer safety status from the
    # absence of a crisis field; it means "not checked", not "clear".


@dataclass
class FusedReport:
    session_id: str
    user_id: str | None
    liveness: LivenessReport
    language: LanguageIdResult | None
    non_semantic: NonSemanticSignals | None
    semantic: SemanticSignals | None
    fused_scores: dict["Disorder", "DisorderScore"]
    """Depression/anxiety/bipolar/PTSD scores after the acoustic-primary
    / sentiment-boost fusion. Falls back to the non-semantic-only scores
    unmodified when semantic signals are unavailable."""

    stopped_reason: str | None = None
    """Set (and everything else left minimal) when the pipeline halted
    early — e.g. liveness gate rejected the clip as spoofed."""


@dataclass
class AcousticFeatureVector:
    feature_set: str
    features: dict[str, float]
    speech_ratio: float
    num_pauses: int
    mean_pause_duration_s: float
    total_pause_duration_s: float
    speech_to_pause_ratio: float
    response_latency_s: float
    """Time to first detected speech onset within the clip. This is a
    within-clip proxy, not true stimulus-response latency, unless the
    caller passes a clip that starts exactly at prompt onset."""


@dataclass
class ConfoundFlags:
    """Caller-supplied context the referral logic should surface, never
    silently absorb into the score."""

    age_years: float | None = None
    caffeine_last_2h: bool | None = None
    sedating_medication: bool | None = None
    notes: str | None = None

    def applicable_confounds(self, disorder: "Disorder") -> list[str]:
        flags = []
        if self.age_years is not None and self.age_years >= 65:
            flags.append("age >= 65 lowers F0 and may confound acoustic depression/anxiety cues")
        if disorder == Disorder.ANXIETY and self.caffeine_last_2h:
            flags.append("caffeine within 2h may elevate arousal-linked anxiety features")
        if disorder == Disorder.DEPRESSION and self.sedating_medication:
            flags.append("sedating medication may flatten prosody independent of mood state")
        return flags


@dataclass
class DisorderScore:
    disorder: Disorder
    probability: float | None
    """Calibrated probability of clinically-significant severity. None
    until a calibration mapping exists (Phase 7 eval-harness deliverable,
    pending labeled validation e.g. against DAIC-WOZ) — never fabricated
    from raw_score in the meantime."""

    raw_score: float | None
    """Backbone's raw, uncalibrated output: Kintsugi DAM's continuous
    score for depression/anxiety, or a composite baseline-deviation
    statistic for the bipolar/PTSD heuristic heads. Never present this
    to end users as a probability."""

    severity_level: int | None
    """Quantized severity bucket if the backbone provides one. None when
    abstaining or when only continuous output is available."""

    confidence: float
    abstain: bool
    abstain_reason: str | None
    is_adjunct_only: bool
    """True for bipolar_state / ptsd_hyperarousal: these must be labeled
    as adjunct/state signals requiring repeated sampling, never a
    single-session diagnostic claim."""

    confounds: list[str] = field(default_factory=list)
    model_provenance: str = ""


@dataclass
class AcousticScreeningResult:
    session_id: str
    user_id: str | None
    quality: AudioQualityReport
    features: AcousticFeatureVector | None
    scores: dict[Disorder, DisorderScore]
