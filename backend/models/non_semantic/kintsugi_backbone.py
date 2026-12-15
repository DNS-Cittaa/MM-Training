"""Wrapper around the open-sourced Kintsugi Health DAM (Depression-Anxiety
Model), Apache 2.0, huggingface.co/KintsugiHealth/dam.

The repo ships its own `pipeline.py` (built on Whisper-Small EN
internally) rather than a standard transformers model class, so we pull
the repo snapshot and import its `Pipeline` class directly, per the
model card's documented usage:

    from pipeline import Pipeline
    pipeline = Pipeline()
    result = pipeline.run_on_file("sample.wav", quantize=True)
    # -> {"depression": score, "anxiety": score}

NOTE: this wrapper was built from the published model card's usage
example, not from direct inspection of the repo internals. Confirm
against the actual downloaded repo contents (file/class names can drift
between model card revisions) before relying on this in anything beyond
a prototype.
"""

from __future__ import annotations

import logging

from backend.models.common.config import KintsugiBackboneConfig
from backend.models.common.hf_custom_module import CustomModuleLoadError, load_module_from_repo

logger = logging.getLogger(__name__)

_pipeline_instance = None  # lazy singleton; loading pulls model weights


def get_kintsugi_pipeline(config: KintsugiBackboneConfig):
    global _pipeline_instance
    if _pipeline_instance is None:
        module = load_module_from_repo(config.repo_id, "pipeline.py", "kintsugi_dam_pipeline")
        if not hasattr(module, "Pipeline"):
            raise CustomModuleLoadError(
                f"pipeline.py in {config.repo_id} does not expose a `Pipeline` class "
                "as documented on its model card."
            )
        _pipeline_instance = module.Pipeline()
    return _pipeline_instance


def run_kintsugi_dam(audio_path: str, config: KintsugiBackboneConfig) -> dict[str, float] | None:
    """Returns {"depression": ..., "anxiety": ...} or None on failure.

    Caller (disorder_heads.py) is responsible for deciding whether a
    None result triggers an abstain.
    """
    try:
        pipeline = get_kintsugi_pipeline(config)
        return pipeline.run_on_file(audio_path, quantize=config.quantize)
    except Exception as exc:
        logger.warning("Kintsugi DAM inference failed, falling back: %s", exc)
        return None
