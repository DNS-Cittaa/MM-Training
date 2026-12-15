import _common
from _common import get_trimmed_clip_path, header, stage_status, timer

from backend.models.common.config import KintsugiBackboneConfig
from backend.models.non_semantic.kintsugi_backbone import run_kintsugi_dam

header("05 - Kintsugi DAM (depression/anxiety backbone)")

path = get_trimmed_clip_path()
cfg = KintsugiBackboneConfig()

try:
    with timer() as t:
        result = run_kintsugi_dam(path, cfg)
    print("result:", result)
    print(f"elapsed: {t.elapsed:.1f}s")

    if result and "depression" in result and "anxiety" in result:
        stage_status("PASS")
    else:
        stage_status("FAIL", "backbone returned None or malformed result - see warnings above")
except Exception as exc:
    print("EXCEPTION:", repr(exc))
    stage_status("FAIL", str(exc))
