import _common
from _common import get_trimmed_clip_path, header, stage_status, timer

from backend.models.common.audio_quality import compute_vad_speech_mask, load_audio_mono16k
from backend.models.common.config import AcousticFeatureConfig, IngestGateConfig
from backend.models.non_semantic.acoustic_features import extract_acoustic_features

header("02 - eGeMAPS acoustic feature extraction")

ingest_cfg = IngestGateConfig()
path = get_trimmed_clip_path()
samples, sr = load_audio_mono16k(path, ingest_cfg.target_sample_rate)

try:
    with timer() as t:
        speech_mask = compute_vad_speech_mask(
            samples, sr, ingest_cfg.vad_frame_ms, ingest_cfg.vad_aggressiveness
        )
        features = extract_acoustic_features(
            samples, sr, speech_mask, ingest_cfg.vad_frame_ms, AcousticFeatureConfig()
        )

    print("feature_set:", features.feature_set)
    print("n features:", len(features.features))
    print("speech_ratio:", features.speech_ratio)
    print("num_pauses:", features.num_pauses, "| mean_pause_s:", round(features.mean_pause_duration_s, 3))
    print("speech_to_pause_ratio:", round(features.speech_to_pause_ratio, 2))
    for key in (
        "F0semitoneFrom27.5Hz_sma3nz_amean",
        "loudness_sma3_amean",
        "jitterLocal_sma3nz_amean",
        "shimmerLocaldB_sma3nz_amean",
        "HNRdBACF_sma3nz_amean",
    ):
        print(f"  {key}: {features.features.get(key)}")
    print(f"elapsed: {t.elapsed:.1f}s")

    ok = len(features.features) == 88
    stage_status("PASS" if ok else "FAIL", "" if ok else f"expected 88 features, got {len(features.features)}")
except Exception as exc:
    print("EXCEPTION:", repr(exc))
    stage_status("FAIL", str(exc))
