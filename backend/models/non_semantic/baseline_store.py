"""Per-user rolling acoustic baseline, used only by the bipolar-state and
PTSD-hyperarousal heads.

Those two heads must not make single-session claims (see project
guardrails) — they need deviation from a per-user baseline built up
over repeated sessions. This store keeps a small, interpretable set of
features (not the full ~88-d eGeMAPS vector, which would be unstable to
z-score against a handful of prior sessions) and updates them with
Welford's online algorithm so it never needs to hold raw history.
"""


from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

from backend.models.common.config import BaselineStoreConfig

BASELINE_TRACKED_FEATURES = [
    "F0semitoneFrom27.5Hz_sma3nz_amean",
    "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
    "loudness_sma3_amean",
    "loudness_sma3_stddevNorm",
    "jitterLocal_sma3nz_amean",
    "shimmerLocaldB_sma3nz_amean",
    "HNRdBACF_sma3nz_amean",
    "speech_to_pause_ratio",
    "response_latency_s",
]


@dataclass
class UserBaselineStats:
    n: int = 0
    mean: dict[str, float] = field(default_factory=dict)
    m2: dict[str, float] = field(default_factory=dict)  # sum of squared deviations

    def variance(self, feature: str) -> float:
        if self.n < 2:
            return 0.0
        return self.m2.get(feature, 0.0) / (self.n - 1)

    def stddev(self, feature: str) -> float:
        return math.sqrt(self.variance(feature))


class BaselineStore:
    def __init__(self, config: BaselineStoreConfig):
        self._path = config.store_path
        self._min_sessions = config.min_prior_sessions_for_deviation
        self._data: dict[str, UserBaselineStats] = self._load()

    def _load(self) -> dict[str, UserBaselineStats]:
        if not os.path.exists(self._path):
            return {}
        with open(self._path) as f:
            raw = json.load(f)
        return {
            user_id: UserBaselineStats(n=v["n"], mean=v["mean"], m2=v["m2"])
            for user_id, v in raw.items()
        }

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self._path) or ".", exist_ok=True)
        raw = {
            user_id: {"n": s.n, "mean": s.mean, "m2": s.m2}
            for user_id, s in self._data.items()
        }
        with open(self._path, "w") as f:
            json.dump(raw, f, indent=2)

    @property
    def min_prior_sessions(self) -> int:
        return self._min_sessions

    def session_count(self, user_id: str) -> int:
        return self._data.get(user_id, UserBaselineStats()).n

    def has_sufficient_baseline(self, user_id: str) -> bool:
        return self.session_count(user_id) >= self._min_sessions

    def compute_deviation_zscores(
        self, user_id: str, session_features: dict[str, float]
    ) -> dict[str, float]:
        """Z-score of this session's tracked features against the prior
        baseline (i.e. computed BEFORE this session is folded in)."""
        stats = self._data.get(user_id)
        if stats is None or stats.n < self._min_sessions:
            return {}

        z_scores = {}
        for feature in BASELINE_TRACKED_FEATURES:
            if feature not in session_features or feature not in stats.mean:
                continue
            std = stats.stddev(feature)
            if std < 1e-9:
                continue
            z_scores[feature] = (session_features[feature] - stats.mean[feature]) / std
        return z_scores

    def update(self, user_id: str, session_features: dict[str, float]) -> None:
        """Fold this session's tracked features into the running baseline
        using Welford's online mean/variance update."""
        stats = self._data.setdefault(user_id, UserBaselineStats())
        stats.n += 1
        for feature in BASELINE_TRACKED_FEATURES:
            if feature not in session_features:
                continue
            value = session_features[feature]
            if not math.isfinite(value):
                continue
            old_mean = stats.mean.get(feature, value)
            new_mean = old_mean + (value - old_mean) / stats.n
            old_m2 = stats.m2.get(feature, 0.0)
            new_m2 = old_m2 + (value - old_mean) * (value - new_mean)
            stats.mean[feature] = new_mean
            stats.m2[feature] = new_m2
        self._save()
