"""Liveness/anti-spoof gate — diagram 1: "AASIST2 anti-spoof check".

"AASIST2" itself has no public weight release (see project notes). Of
the two real successors checked:
  - MTUCI/AASIST3: deprecated by its own README, CC BY-NC-ND 4.0
    (blocks commercial use AND derivatives), weak cross-domain EER
    (28-44% on most out-of-training-distribution benchmarks).
  - lab260/Spectra-AASIST3: Apache-2.0, actively listed on the Speech
    Anti-Spoofing Arena, strong cross-domain EER (0.44-4.38% on most
    benchmarks, 15.09% on the hardest adversarial set).
This wraps the latter.

Verification note: unlike the Kintsugi/MTUCI wrappers elsewhere in this
codebase (built from README usage snippets that turned out to be
inaccurate for MTUCI), this wrapper was built by actually downloading
the repo and reading model.py directly — SpectraAASIST3(nn.Module,
PyTorchModelHubMixin) is real and self-contained. NOT verified: an
actual live inference call. Loading it pulls facebook/wav2vec2-xls-r-300m
(~1.2GB) as a throwaway base architecture (immediately overwritten by
the checkpoint, per the model's own README) plus the Spectra-AASIST3
weights themselves — a heavy download this pass didn't execute.

Preprocessing (preemphasis 0.97 + deterministic 64,600-sample window,
tile-repeat if shorter) is applied here, not inside the model — the
repo's own wrapper does this externally too, per its README. Note the
model's internal KANAASIST config says nb_samp=64400 vs. the README's
64,600 — a 200-sample discrepancy in the source neither this wrapper
nor the README's own text resolves; using the README's documented 64,600
since that's what produced its published benchmark scores.
"""

from __future__ import annotations

import logging

import numpy as np

from backend.models.common.config import LivenessGateConfig
from backend.models.common.hf_custom_module import load_module_from_repo
from backend.models.common.schemas import LivenessReport

logger = logging.getLogger(__name__)

_model = None

# Pinned decision threshold on the raw bona-fide logit, from the model's
# own `classify()` method — this is the calibrated boundary that produced
# the published Arena benchmark scores, preferred over an arbitrary 0.5
# cutoff on a softmax'd probability.
_BONAFIDE_LOGIT_THRESHOLD = -1.0625009


def _get_model(config: LivenessGateConfig):
    global _model
    if _model is None:
        module = load_module_from_repo(config.repo_id, "model.py", "spectra_aasist3_module")
        _model = module.SpectraAASIST3.from_pretrained(config.repo_id)
        _model.eval()
    return _model


def _preprocess(samples: np.ndarray, target_len: int) -> np.ndarray:
    """Preemphasis (0.97) + deterministic window to target_len samples,
    tile-repeating short clips rather than zero-padding (per the source
    README — zero-padding would look anomalous to a model trained on
    tile-repeated short utterances)."""
    preemphasized = np.append(samples[0], samples[1:] - 0.97 * samples[:-1])

    if len(preemphasized) >= target_len:
        return preemphasized[:target_len].astype(np.float32)

    repeats = int(np.ceil(target_len / len(preemphasized)))
    tiled = np.tile(preemphasized, repeats)
    return tiled[:target_len].astype(np.float32)


def run_liveness_gate(samples: np.ndarray, sr: int, config: LivenessGateConfig) -> LivenessReport:
    if not config.enabled:
        return LivenessReport(spoof_probability=None, is_spoofed=False, passed=True)

    if sr != 16000:
        return LivenessReport(
            spoof_probability=None,
            is_spoofed=False,
            passed=False,
            failure_reason=f"liveness gate expects 16kHz audio, got {sr}Hz",
        )

    try:
        import torch

        model = _get_model(config)
        windowed = _preprocess(samples, config.input_samples)
        x = torch.from_numpy(windowed).unsqueeze(0)  # (1, samples)

        with torch.inference_mode():
            logits = model(x)
            bonafide_logit = logits[0, 1].item()
            spoof_probability = float(torch.softmax(logits, dim=1)[0, 0].item())

        is_spoofed = bonafide_logit <= _BONAFIDE_LOGIT_THRESHOLD

    except Exception as exc:
        logger.warning("liveness gate failed to run: %s", exc)
        # Fail-closed: an audio path we can't verify is not one we score.
        return LivenessReport(
            spoof_probability=None,
            is_spoofed=False,
            passed=False,
            failure_reason=f"liveness gate unavailable: {exc}",
        )

    return LivenessReport(
        spoof_probability=spoof_probability,
        is_spoofed=is_spoofed,
        passed=not is_spoofed,
        failure_reason="classified as spoofed/synthetic audio" if is_spoofed else None,
    )
