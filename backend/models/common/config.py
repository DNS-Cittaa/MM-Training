"""Central configuration for the acoustic screening pipeline.

All thresholds and optional components are collected here so licensing
or methodology decisions (e.g. swapping openSMILE, disabling Kintsugi)
are one-line changes, not code surgery.
"""


from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class IngestGateConfig:
    """Data-hygiene gate applied before any feature extraction."""

    min_duration_s: float = 60.0
    """Minimum usable-speech duration. Below this, abstain outright."""

    target_sample_rate: int = 16000

    min_snr_db: float = 10.0
    """Below this estimated SNR, quality is too poor to trust features."""

    max_clipping_fraction: float = 0.01
    """Fraction of samples at/near full scale before we flag clipping."""

    min_speech_ratio: float = 0.15
    """Fraction of the clip that must be VAD-detected speech."""

    vad_frame_ms: int = 30
    vad_aggressiveness: int = 2  # webrtcvad 0 (permissive) - 3 (aggressive)

    speech_content_check_enabled: bool = True
    """Reject clips classified as music/song rather than speech."""

    speech_content_model: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
    min_speech_label_confidence: float = 0.3


@dataclass
class LivenessGateConfig:
    """Anti-spoofing gate: reject synthetic/replayed audio before it
    reaches any disorder head. Runs immediately after preprocessing.
    """

    enabled: bool = True
    repo_id: str = "lab260/Spectra-AASIST3"
    """MTUCI/AASIST3 (an earlier candidate) is deprecated by its own
    README, CC BY-NC-ND 4.0 licensed (blocks commercial use), and has
    weak cross-domain EER (28-44% on most out-of-distribution
    benchmarks). lab260/Spectra-AASIST3 is Apache-2.0 and generalizes
    far better (0.44-4.38% EER on most benchmarks, 15.09% on the
    hardest adversarial set) — see common/liveness_gate.py docstring."""

    input_samples: int = 64_600  # ~4s @ 16kHz, the model's expected window
    spoof_probability_threshold: float = 0.5
    """Above this spoof probability, reject the clip outright."""


@dataclass
class LanguageIdConfig:
    """Audio-level language ID (Whisper's built-in detector), run once
    after the liveness gate. Refinement against the ASR transcript
    (IndicLID, text-based) happens later in the semantic path — it
    cannot run on raw audio."""

    min_confidence: float = 0.5
    """Below this, tag as 'uncertain' and let ASR fall back to
    multilingual auto-detect rather than forcing a language."""


@dataclass
class EmbeddingBackboneConfig:
    """Which speech-representation backbone(s) feed the biomarker heads.
    Both are wired in per your request, to compare which performs
    better before committing to one."""

    use_emotion2vec: bool = True
    emotion2vec_model_id: str = "iic/emotion2vec_plus_base"  # via funasr

    use_trillsson: bool = True
    trillsson_tfhub_handle: str = "https://tfhub.dev/google/nonsemantic-speech-benchmark/trillsson5/1"


@dataclass
class HumeConfig:
    """Hume AI Expression Measurement API — RESEARCH/BENCHMARK USE ONLY.

    This is the only cloud-dependent model anywhere in this pipeline —
    every other backbone (Kintsugi, emotion2vec, TRILLsson, Whisper,
    the liveness gate) runs locally and never sends voice data
    anywhere. Per project decision, this is disabled by default and is
    only ever run against local test fixtures (testing/Audiofile/,
    testing/) to compare its output against the local backbones —
    it is deliberately NOT referenced anywhere in frontend/, which
    handles real end-user audio and must keep it on-device.
    """

    enabled: bool = False

    # Hume's "Expression Measurement" product issues separately scoped
    # keys (Write / Read) rather than a single key. Submitting audio for
    # measurement is a write-type operation, so that's the one this
    # module actually authenticates with today. The read key is stored
    # for a possible future feature that queries past runs — nothing
    # uses it yet. (This two-key split is specific to Hume's current
    # dashboard for this product; treat it as confirmed from the actual
    # dashboard, not from Hume's general docs, which describe a
    # different API-key/secret-key pairing used for a different purpose
    # — minting client-side access tokens, which doesn't apply here.)
    write_api_key_env_var: str = "HUME_API_KEY_WRITE"
    read_api_key_env_var: str = "HUME_API_KEY_READ"


@dataclass
class SemanticConfig:
    whisper_model: str = "large-v3"
    indiclid_enabled: bool = True
    """Refines/verifies language & script on the ASR transcript. Only
    meaningful for Indic-language content; a no-op elsewhere."""

    sentiment_model: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    """Multilingual (incl. Hindi) sentiment model — a first-pass default,
    not validated against this project's specific speech domain yet."""

    # Crisis detection / escalation intentionally NOT implemented yet —
    # deferred pending a clinically-reviewed detection approach and a
    # real notification channel to escalate to. See non_semantic and
    # fusion docstrings for how the pipeline behaves in the meantime.


@dataclass
class FusionConfig:
    acoustic_weight: float = 0.7
    sentiment_weight: float = 0.3
    """'Acoustic primary, sentiment boost': sentiment nudges the fused
    score but never dominates it. Unvalidated starting weights — tune
    once labeled data is available (Phase 7)."""


@dataclass
class AcousticFeatureConfig:
    feature_set: str = "eGeMAPSv02"  # default, per published-work comparability
    use_compare_2016: bool = False  # heavier 6,373-feature set, opt-in
    """openSMILE open-source build is research/private-use only; a
    commercial license from audEERING is required before any commercial
    launch. See pre-launch checklist in project notes."""


@dataclass
class KintsugiBackboneConfig:
    enabled: bool = True
    repo_id: str = "KintsugiHealth/dam"
    min_duration_s: float = 30.0  # the model's own stated minimum
    quantize: bool = True  # severity buckets vs. continuous score


@dataclass
class BaselineStoreConfig:
    store_path: str = "model/_baseline_store.json"
    min_prior_sessions_for_deviation: int = 3
    """Bipolar/PTSD heads require this many prior sessions before they
    will emit anything but an abstain — single-session state claims are
    out of scope by design."""


@dataclass
class AbstainGateConfig:
    min_confidence: float = 0.55
    """Below this calibrated confidence, return insufficient-signal."""


@dataclass
class PipelineConfig:
    ingest: IngestGateConfig = field(default_factory=IngestGateConfig)
    liveness: LivenessGateConfig = field(default_factory=LivenessGateConfig)
    language_id: LanguageIdConfig = field(default_factory=LanguageIdConfig)
    acoustic: AcousticFeatureConfig = field(default_factory=AcousticFeatureConfig)
    kintsugi: KintsugiBackboneConfig = field(default_factory=KintsugiBackboneConfig)
    embedding: EmbeddingBackboneConfig = field(default_factory=EmbeddingBackboneConfig)
    baseline: BaselineStoreConfig = field(default_factory=BaselineStoreConfig)
    abstain: AbstainGateConfig = field(default_factory=AbstainGateConfig)
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
