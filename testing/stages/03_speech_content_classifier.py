import _common
from _common import get_trimmed_clip_path, header, stage_status, timer

from backend.models.common.audio_quality import classify_speech_content, load_audio_mono16k
from backend.models.common.config import IngestGateConfig

header("03 - speech-vs-music content classifier")

cfg = IngestGateConfig()
path = get_trimmed_clip_path()
samples, sr = load_audio_mono16k(path, cfg.target_sample_rate)

try:
    with timer() as t:
        label, confidence = classify_speech_content(samples, sr, cfg.speech_content_model)
    print("label:", label, "| confidence:", confidence)
    print(f"elapsed: {t.elapsed:.1f}s")

    if label is None:
        stage_status("FAIL", "classifier unavailable (see warnings above)")
    elif label.lower() == "speech":
        stage_status("PASS")
    else:
        stage_status("FAIL", f"expected 'Speech', got '{label}'")
except Exception as exc:
    print("EXCEPTION:", repr(exc))
    stage_status("FAIL", str(exc))
