"""Shared loader for Hugging Face repos that ship custom Python modules
rather than a standard transformers model class (Kintsugi DAM, AASIST3
both do this). Downloads the repo snapshot and imports a named module
from it by file path.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


class CustomModuleLoadError(RuntimeError):
    pass


def load_module_from_repo(repo_id: str, module_filename: str, import_name: str):
    """Download `repo_id`'s snapshot and import `module_filename` from it
    under `import_name`. Raises CustomModuleLoadError with an actionable
    message if the expected file/attributes aren't where documented.

    These repos are typically flat script directories that use bare
    top-level imports for sibling files (`from model import X`,
    `from config import Y`) as if their own directory were the only
    thing on sys.path — confirmed the hard way: Kintsugi DAM's
    pipeline.py does `from model import Classifier`. At the time this
    was found, this project's own top-level package was itself named
    `model`, so that bare import resolved to *our* cached package
    instead of the repo's model.py, and failed. The project has since
    been renamed to `backend.models`, so that specific collision no
    longer applies — but the same risk exists for ANY foreign repo
    whose sibling filenames (`config`, `utils`, etc.) happen to match
    something already in sys.modules, so the generic shadow-and-restore
    guard below is kept regardless of this project's current package
    name.

    Fix: shadow any sys.modules entry whose name collides with a
    top-level .py file in the downloaded repo for the duration of the
    load, then restore it — so the foreign code sees only its own
    siblings, and this process's own module cache is untouched
    afterward.
    """
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(repo_id=repo_id)
    module_path = Path(local_dir) / module_filename
    if not module_path.exists():
        raise CustomModuleLoadError(
            f"Expected {module_filename} in {local_dir} per the {repo_id} model card, "
            "but it was not found. The repo layout may have changed — inspect "
            f"{local_dir} and update the caller accordingly."
        )

    sibling_names = {p.stem for p in Path(local_dir).glob("*.py")}
    saved_modules = {name: sys.modules.pop(name) for name in sibling_names if name in sys.modules}

    sys.path.insert(0, local_dir)
    try:
        spec = importlib.util.spec_from_file_location(import_name, module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(local_dir)
        for name in sibling_names:
            sys.modules.pop(name, None)  # drop whatever the foreign load put there
        sys.modules.update(saved_modules)  # restore ours

    return module
