"""Additional acoustic metrics in natural units (Hz, %, counts) for
display purposes — eGeMAPS (acoustic_features.py) reports pitch in
semitones-from-27.5Hz and has no literal spectral-centroid or
zero-crossing-rate field, so these are computed directly via librosa
rather than back-converted from eGeMAPS functionals, which would be
both more error-prone and less meaningful (eGeMAPS's semitone/
normalized-stddev transforms weren't designed to round-trip to Hz).

Not part of the core pipeline's typed contract (AcousticFeatureVector)
— this exists specifically to enrich the frontend demo's report with
numbers people recognize (Hz, %) instead of only bucketed labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np


@dataclass
class PitchStats:
    mean_hz: float | None
    stddev_hz: float | None
    min_hz: float | None
    max_hz: float | None


@dataclass
class SpectralStats:
    centroid_hz: float
    zero_crossing_rate: float


def extract_pitch_stats(samples: np.ndarray, sr: int) -> PitchStats:
    """Mean/stddev/min/max fundamental frequency in Hz, via librosa's
    pYIN estimator over voiced frames only. Returns all-None if no
    voiced frames were detected (e.g. a clip that's entirely unvoiced
    or too short for pYIN's frame length)."""
    try:
        f0, voiced_flag, _ = librosa.pyin(
            samples.astype(np.float32),
            sr=sr,
            fmin=librosa.note_to_hz("C2"),  # ~65 Hz, below typical adult male floor
            fmax=librosa.note_to_hz("C6"),  # ~1047 Hz, above typical adult female ceiling
        )
        voiced_f0 = f0[voiced_flag] if voiced_flag is not None else f0[~np.isnan(f0)]
        voiced_f0 = voiced_f0[~np.isnan(voiced_f0)]
    except Exception:
        voiced_f0 = np.array([])

    if voiced_f0.size == 0:
        return PitchStats(mean_hz=None, stddev_hz=None, min_hz=None, max_hz=None)

    return PitchStats(
        mean_hz=float(np.mean(voiced_f0)),
        stddev_hz=float(np.std(voiced_f0)),
        min_hz=float(np.min(voiced_f0)),
        max_hz=float(np.max(voiced_f0)),
    )


def extract_spectral_stats(samples: np.ndarray, sr: int) -> SpectralStats:
    centroid = librosa.feature.spectral_centroid(y=samples.astype(np.float32), sr=sr)
    zcr = librosa.feature.zero_crossing_rate(samples.astype(np.float32))
    return SpectralStats(
        centroid_hz=float(np.mean(centroid)),
        zero_crossing_rate=float(np.mean(zcr)),
    )
