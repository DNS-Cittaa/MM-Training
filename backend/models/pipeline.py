"""Top-level orchestrator — diagram 1.

    Audio input -> Preprocessing -> Liveness gate -> [Spoofed? -> Stop]
                 -> Language ID -> Non-semantic path (3a)
                                 -> Semantic path (3b)
                 -> Fusion & report

Crisis override at the fusion stage is NOT implemented — see
backend/models/semantic/pipeline.py and backend/models/fusion/fusion.py docstrings for
why, and what "not checked" vs "clear" means for callers.
"""

from __future__ import annotations

from backend.models.common.audio_quality import compute_vad_speech_mask, run_ingest_gate
from backend.models.common.config import PipelineConfig
from backend.models.common.language_id import detect_language
from backend.models.common.liveness_gate import run_liveness_gate
from backend.models.common.schemas import ConfoundFlags, FusedReport
from backend.models.fusion.fusion import fuse_scores
from backend.models.non_semantic.pipeline import run_non_semantic_path
from backend.models.semantic.pipeline import run_semantic_path


def run_pipeline(
    audio_path: str,
    session_id: str,
    user_id: str | None = None,
    confounds: ConfoundFlags | None = None,
    config: PipelineConfig | None = None,
) -> FusedReport:
    config = config or PipelineConfig()
    confounds = confounds or ConfoundFlags()

    # --- Preprocessing + data-hygiene gate ---
    quality, samples, sr = run_ingest_gate(audio_path, config.ingest)

    # --- Liveness gate (fail-closed: unverifiable audio is not scored) ---
    liveness = run_liveness_gate(samples, sr, config.liveness)
    if not liveness.passed:
        reason = liveness.failure_reason or "liveness gate rejected the clip as spoofed"
        return FusedReport(
            session_id=session_id,
            user_id=user_id,
            liveness=liveness,
            language=None,
            non_semantic=None,
            semantic=None,
            fused_scores={},
            stopped_reason=reason,
        )

    # --- Language ID (audio-level; IndicLID text-refinement happens inside the semantic path) ---
    language = detect_language(samples, sr, config.language_id, config.semantic.whisper_model)

    # --- Non-semantic (acoustic) path ---
    speech_mask = compute_vad_speech_mask(
        samples, sr, config.ingest.vad_frame_ms, config.ingest.vad_aggressiveness
    )
    non_semantic = run_non_semantic_path(
        samples, sr, speech_mask, audio_path, quality, user_id, confounds, config
    )

    # --- Semantic (transcript) path ---
    semantic = run_semantic_path(samples, language, config.semantic)

    # --- Fusion & report ---
    fused_scores = fuse_scores(non_semantic, semantic, config.fusion)

    return FusedReport(
        session_id=session_id,
        user_id=user_id,
        liveness=liveness,
        language=language,
        non_semantic=non_semantic,
        semantic=semantic,
        fused_scores=fused_scores,
        stopped_reason=None,
    )
