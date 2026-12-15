import os

import _common
from _common import get_trimmed_clip_path, header, stage_status, timer

from backend.models.common.audio_quality import load_audio_mono16k
from backend.models.common.config import HumeConfig
from backend.models.non_semantic.hume_backbone import run_hume_expression_measurement

header("11 - Hume AI Expression Measurement (RESEARCH/BENCHMARK ONLY)")

print(
    "This stage sends audio to Hume's cloud API, unlike every other stage in this "
    "suite which runs fully locally. It only ever runs against the local test "
    "fixture below - never wire this into frontend/, which handles real "
    "end-user audio and must keep it on-device. See backend/models/common/config.py:HumeConfig."
)
print()

if os.environ.get("HUME_API_KEY_WRITE") is None:
    print("HUME_API_KEY_WRITE not set in the environment.")
    stage_status("SKIP", "HUME_API_KEY_WRITE not set")
else:
    path = get_trimmed_clip_path()
    samples, sr = load_audio_mono16k(path, 16000)
    cfg = HumeConfig(enabled=True)

    try:
        with timer() as t:
            result = run_hume_expression_measurement(samples, sr, cfg)
        print(f"elapsed: {t.elapsed:.1f}s (streamed at <=1x playback speed, per Hume's send-rate limit)")

        if not result.available:
            print("unavailable:", result.error)
            stage_status("FAIL", result.error or "unknown failure")
        else:
            print(f"utterances detected: {result.num_utterances}, measurements: {result.num_measurements}")
            print("top expressions (session-averaged):")
            for name, prob in result.top_expressions:
                print(f"  {name}: {prob:.3f}")
            print("top voice attributes (session-averaged):")
            for name, prob in result.top_voice_attributes:
                print(f"  {name}: {prob:.3f}")
            stage_status("PASS")
    except Exception as exc:
        print("EXCEPTION:", repr(exc))
        stage_status("FAIL", str(exc))
