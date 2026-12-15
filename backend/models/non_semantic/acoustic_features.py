"""eGeMAPS acoustic feature extraction (openSMILE) plus VAD-derived
pause/timing statistics that eGeMAPS itself does not provide.

Licensing note: the openSMILE open-source build is licensed for
private/research/educational use only. A commercial license from
audEERING is required before any commercial launch — see
model/config.py:AcousticFeatureConfig and the project's pre-launch
checklist.
"""


from __future__ import annotations

import numpy as np
import opensmile

from backend.models.common.config import AcousticFeatureConfig
from backend.models.common.schemas import AcousticFeatureVector


def _build_smile(config: AcousticFeatureConfig) -> dict[str, opensmile.Smile]:
    extractors = {
        "eGeMAPSv02": opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
    }
    if config.use_compare_2016:
        extractors["ComParE_2016"] = opensmile.Smile(
            feature_set=opensmile.FeatureSet.ComParE_2016,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
    return extractors


def extract_opensmile_features(
    samples: np.ndarray, sr: int, config: AcousticFeatureConfig
) -> tuple[str, dict[str, float]]:
    extractors = _build_smile(config)
    merged: dict[str, float] = {}
    labels = []
    for name, smile in extractors.items():
        df = smile.process_signal(samples, sr)
        row = df.iloc[0].to_dict()
        prefix = "" if name == "eGeMAPSv02" else f"{name.lower()}_"
        merged.update({f"{prefix}{k}": float(v) for k, v in row.items()})
        labels.append(name)
    return "+".join(labels), merged


def extract_pause_timing_features(
    speech_mask: np.ndarray, frame_s: float
) -> dict[str, float]:
    """Derive pause count/duration, speech-to-pause ratio, and
    within-clip response latency from the VAD speech mask.

    This is an acoustic-only proxy for speech rate / articulation rate:
    true words-per-second requires the ASR/linguistic channel, which is
    out of scope for this audio-only phase.
    """
    if len(speech_mask) == 0:
        return {
            "num_pauses": 0,
            "mean_pause_duration_s": 0.0,
            "total_pause_duration_s": 0.0,
            "total_speech_duration_s": 0.0,
            "speech_to_pause_ratio": 0.0,
            "response_latency_s": float("nan"),
        }

    pause_durations = []
    run_len = 0
    for is_speech in speech_mask:
        if not is_speech:
            run_len += 1
        else:
            if run_len > 0:
                pause_durations.append(run_len * frame_s)
            run_len = 0
    if run_len > 0:
        pause_durations.append(run_len * frame_s)

    total_speech_s = float(np.sum(speech_mask) * frame_s)
    total_pause_s = float(sum(pause_durations))

    first_speech_idx = int(np.argmax(speech_mask)) if speech_mask.any() else None
    response_latency_s = first_speech_idx * frame_s if first_speech_idx is not None else float("nan")

    return {
        "num_pauses": len(pause_durations),
        "mean_pause_duration_s": float(np.mean(pause_durations)) if pause_durations else 0.0,
        "total_pause_duration_s": total_pause_s,
        "total_speech_duration_s": total_speech_s,
        "speech_to_pause_ratio": (total_speech_s / total_pause_s) if total_pause_s > 0 else float("inf"),
        "response_latency_s": response_latency_s,
    }


def extract_acoustic_features(
    samples: np.ndarray,
    sr: int,
    speech_mask: np.ndarray,
    vad_frame_ms: int,
    config: AcousticFeatureConfig,
) -> AcousticFeatureVector:
    feature_set_label, opensmile_features = extract_opensmile_features(samples, sr, config)
    timing = extract_pause_timing_features(speech_mask, vad_frame_ms / 1000.0)

    speech_ratio = float(np.mean(speech_mask)) if len(speech_mask) else 0.0

    return AcousticFeatureVector(
        feature_set=feature_set_label,
        features=opensmile_features,
        speech_ratio=speech_ratio,
        num_pauses=int(timing["num_pauses"]),
        mean_pause_duration_s=timing["mean_pause_duration_s"],
        total_pause_duration_s=timing["total_pause_duration_s"],
        speech_to_pause_ratio=timing["speech_to_pause_ratio"],
        response_latency_s=timing["response_latency_s"],
    )
