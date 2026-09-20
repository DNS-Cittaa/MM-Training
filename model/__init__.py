"""Multimodal screening pipeline: liveness gate -> language ID ->
non-semantic (acoustic) path + semantic (transcript) path -> fusion.

See model/pipeline.py for the top-level flow, and the common/,
non_semantic/, semantic/, fusion/ package docstrings for each stage.
Crisis detection/escalation is intentionally not implemented yet — see
model/semantic/pipeline.py.
"""

from model.pipeline import run_pipeline

__all__ = ["run_pipeline"]
