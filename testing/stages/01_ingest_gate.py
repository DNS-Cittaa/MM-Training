import _common
from _common import find_test_audio, header, stage_status, timer

from backend.models.common.audio_quality import run_ingest_gate
from backend.models.common.config import IngestGateConfig

header("01 - ingest gate (preprocessing + quality checks)")

path = find_test_audio()
print("audio file:", path)

cfg = IngestGateConfig()  # full defaults, including the speech-content classifier

try:
    with timer() as t:
        report, samples, sr = run_ingest_gate(path, cfg)
    print(report)
    print(f"elapsed: {t.elapsed:.1f}s")
    if report.passed:
        stage_status("PASS")
    else:
        stage_status("FAIL", "; ".join(report.failure_reasons))
except Exception as exc:
    print("EXCEPTION:", repr(exc))
    stage_status("FAIL", str(exc))
