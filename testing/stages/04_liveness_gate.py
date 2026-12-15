import _common
from _common import get_trimmed_clip_path, header, stage_status, timer

from backend.models.common.audio_quality import load_audio_mono16k
from backend.models.common.config import LivenessGateConfig
from backend.models.common.liveness_gate import run_liveness_gate

header("04 - liveness / anti-spoof gate (Spectra-AASIST3)")

path = get_trimmed_clip_path()
samples, sr = load_audio_mono16k(path, 16000)
cfg = LivenessGateConfig()

try:
    with timer() as t:
        report = run_liveness_gate(samples, sr, cfg)
    print(report)
    print(f"elapsed: {t.elapsed:.1f}s")

    if report.passed and not report.is_spoofed:
        stage_status("PASS")
    else:
        stage_status(
            "FAIL",
            report.failure_reason or "flagged real audio as spoofed (unexpected on a genuine recording)",
        )
except Exception as exc:
    print("EXCEPTION:", repr(exc))
    stage_status("FAIL", str(exc))
