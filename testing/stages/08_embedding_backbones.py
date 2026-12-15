import os

import _common
from _common import get_trimmed_clip_path, header, stage_status, timer

from backend.models.common.audio_quality import load_audio_mono16k
from backend.models.common.config import EmbeddingBackboneConfig
from backend.models.non_semantic.embedding_backbones import run_emotion2vec, run_trillsson

header("08 - embedding backbones (emotion2vec + TRILLsson)")

path = get_trimmed_clip_path()
samples, sr = load_audio_mono16k(path, 16000)
cfg = EmbeddingBackboneConfig()

if os.environ.get("TESTING_SKIP_HEAVY_EMBEDDINGS") == "1":
    print(
        "TESTING_SKIP_HEAVY_EMBEDDINGS=1 set - skipping. Known slow: emotion2vec's "
        "~1.1GB model.pt alone took an estimated ~3h on a throttled connection during "
        "manual testing. Unset this env var to actually exercise both backbones."
    )
    stage_status("SKIP", "TESTING_SKIP_HEAVY_EMBEDDINGS=1")
else:
    failures = []
    for name, fn in (("emotion2vec", run_emotion2vec), ("trillsson", run_trillsson)):
        try:
            with timer() as t:
                out = fn(samples, sr, cfg)
            summary = f"embedding present={out.embedding is not None}"
            if out.embedding:
                summary += f", len={len(out.embedding)}"
            if out.native_emotion_label:
                summary += f", emotion={out.native_emotion_label}"
            print(f"{name}: {summary}")
            print(f"  elapsed: {t.elapsed:.1f}s")
            if out.embedding is None:
                failures.append(f"{name}: ran without error but returned no embedding (see warnings above)")
        except Exception as exc:
            print(f"EXCEPTION ({name}):", repr(exc))
            if "tensorflow" in str(exc).lower():
                failures.append(f"{name}: TensorFlow not installed for this Python version (environment gap, not a code bug)")
            else:
                failures.append(f"{name}: {exc}")

    stage_status("PASS" if not failures else "FAIL", "; ".join(failures))
