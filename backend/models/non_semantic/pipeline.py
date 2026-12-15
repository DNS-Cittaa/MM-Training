"""Non-semantic (acoustic) path orchestrator — diagram 3a.

    audio -> eGeMAPS features -> Kintsugi DAM (depression/anxiety)
                               -> embedding backbones -> biomarker heads
                               -> baseline-deviation heads (bipolar/PTSD)
          -> NonSemanticSignals (feeds fusion)

Callable standalone (e.g. for the eval harness) or from the top-level
backend/models/pipeline.py after the liveness gate and language ID stages.
"""

from __future__ import annotations

import numpy as np

from backend.models.common.config import PipelineConfig
from backend.models.common.schemas import AudioQualityReport, ConfoundFlags, Disorder, NonSemanticSignals
from backend.models.non_semantic.acoustic_features import extract_acoustic_features
from backend.models.non_semantic.baseline_store import BaselineStore
from backend.models.non_semantic.biomarker_heads import build_biomarker_heads
from backend.models.non_semantic.disorder_heads import (
    _abort_with_abstain,
    _session_feature_dict,
    build_bipolar_state_score,
    build_depression_anxiety_scores,
    build_ptsd_hyperarousal_score,
)
from backend.models.non_semantic.embedding_backbones import run_embedding_backbones


def run_non_semantic_path(
    samples: np.ndarray,
    sr: int,
    speech_mask: np.ndarray,
    audio_path: str,
    quality: AudioQualityReport,
    user_id: str | None,
    confounds: ConfoundFlags,
    config: PipelineConfig,
) -> NonSemanticSignals:
    if not quality.passed:
        reason = "audio quality gate failed: " + "; ".join(quality.failure_reasons)
        scores = {
            d: _abort_with_abstain(d, reason, d in (Disorder.BIPOLAR_STATE, Disorder.PTSD_HYPERAROUSAL))
            for d in Disorder
        }
        return NonSemanticSignals(features=None, disorder_scores=scores, embeddings=[], biomarkers=None)

    features = extract_acoustic_features(
        samples, sr, speech_mask, config.ingest.vad_frame_ms, config.acoustic
    )

    baseline_store = BaselineStore(config.baseline)

    depression_anxiety_scores = build_depression_anxiety_scores(
        quality, audio_path, config.kintsugi, config.ingest, config.abstain, confounds
    )
    bipolar_score = build_bipolar_state_score(
        quality, features, baseline_store, user_id, config.ingest, config.abstain, confounds
    )
    ptsd_score = build_ptsd_hyperarousal_score(
        quality, features, baseline_store, user_id, config.ingest, config.abstain, confounds
    )

    if user_id is not None:
        baseline_store.update(user_id, _session_feature_dict(features))

    disorder_scores = {
        **depression_anxiety_scores,
        bipolar_score.disorder: bipolar_score,
        ptsd_score.disorder: ptsd_score,
    }

    embeddings = run_embedding_backbones(samples, sr, config.embedding)
    biomarkers = build_biomarker_heads(embeddings, features)

    return NonSemanticSignals(
        features=features,
        disorder_scores=disorder_scores,
        embeddings=embeddings,
        biomarkers=biomarkers,
    )
