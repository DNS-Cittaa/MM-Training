"""Hume AI Expression Measurement API (audio realtime) — RESEARCH/
BENCHMARK USE ONLY. Not used in the live end-user pipeline.

Deliberately NOT imported anywhere in frontend/ or backend/models/pipeline.py
— per project decision, this is the one model in the whole codebase that
sends voice data to a third-party cloud service, so it is only ever run
against local test fixtures to compare its output against the fully
local backbones (Kintsugi DAM, emotion2vec), never against a real
end-user's recording. See backend/models/common/config.py:HumeConfig.

Verified against the actual installed `hume_expression_measurement`
package source (0.1.0), not just the vendor's docs — a few other vendor
docs in this project turned out to not match their real packages.
`AsyncExpressionMeasurementClient`, `client.audio.connect()`,
`AudioMeasurementResult`, `AudioSessionClosed`, `SessionClose`,
`send_audio_frame`/`send_audio_session_close`, and the
expression/voice-attribute field names (`name`, `probability`) are all
confirmed present and match this module's usage below.

Protocol note: the API enforces a send rate of at most 1 second of
audio per second of wall-clock time, so analyzing a 120s clip takes
~120s here regardless of local compute speed — that's a protocol
constraint, not a bug in this wrapper.

Requires HUME_API_KEY_WRITE in the environment (submitting audio for
measurement is a write-type operation against Hume's "Expression
Measurement" product, which issues separately scoped write/read keys)
and the `hume_expression_measurement` package installed (not in
backend/requirements.txt by default — install separately, see
testing/README.md).
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field

import numpy as np

from backend.models.common.config import HumeConfig

logger = logging.getLogger(__name__)

# 100ms @ 16kHz mono signed 16-bit PCM, per Hume's documented audio format.
FRAME_SIZE = 3200
FRAME_SEND_INTERVAL_S = 0.1


@dataclass
class HumeExpressionResult:
    available: bool
    top_expressions: list[tuple[str, float]] = field(default_factory=list)
    """Session-averaged expression probabilities (e.g. 'joy', 'anxiety',
    'calmness' — 413 possible names), highest first. Averaged across
    every measurement.result received, since this is a single summary
    reading, not the full per-utterance time series."""

    top_voice_attributes: list[tuple[str, float]] = field(default_factory=list)
    num_utterances: int = 0
    num_measurements: int = 0
    error: str | None = None


def _float_to_pcm16le_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


async def _stream_and_collect(samples: np.ndarray, sr: int, api_key: str) -> list[dict]:
    from hume_expression_measurement import (
        AsyncExpressionMeasurementClient,
        AudioMeasurementResult,
        AudioSessionClosed,
        Error,
        SessionClose,
    )

    if sr != 16000:
        raise ValueError(f"Hume audio realtime expects 16kHz audio, got {sr}Hz")

    pcm_bytes = _float_to_pcm16le_bytes(samples)
    client = AsyncExpressionMeasurementClient(api_key=api_key)
    measurements: list[dict] = []

    async with client.audio.connect() as socket:

        async def _collect() -> None:
            async for message in socket:
                if isinstance(message, AudioMeasurementResult):
                    measurements.append(
                        {
                            "utterance_id": message.utterance_id,
                            "expressions": [(e.name, e.probability) for e in message.expressions],
                            "voice_attributes": [(v.name, v.probability) for v in message.voice_attributes],
                        }
                    )
                elif isinstance(message, Error):
                    logger.warning("Hume stream error: %s: %s", message.code, message.message)
                elif isinstance(message, AudioSessionClosed):
                    break

        receiver = asyncio.create_task(_collect())
        try:
            for start in range(0, len(pcm_bytes), FRAME_SIZE):
                frame = pcm_bytes[start : start + FRAME_SIZE]
                if not frame:
                    break
                await socket.send_audio_frame(frame)
                await asyncio.sleep(FRAME_SEND_INTERVAL_S)
            await socket.send_audio_session_close(SessionClose(type="session.close"))
            await receiver
        finally:
            receiver.cancel()

    return measurements


def _average_scores(measurements: list[dict], key: str, top_n: int) -> list[tuple[str, float]]:
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for m in measurements:
        for name, probability in m[key]:
            totals[name] = totals.get(name, 0.0) + probability
            counts[name] = counts.get(name, 0) + 1
    averaged = {name: totals[name] / counts[name] for name in totals}
    return sorted(averaged.items(), key=lambda kv: kv[1], reverse=True)[:top_n]


def run_hume_expression_measurement(
    samples: np.ndarray, sr: int, config: HumeConfig, top_n: int = 10
) -> HumeExpressionResult:
    """Research/benchmark backbone — see module docstring. Caller is
    responsible for only ever calling this with local test-fixture
    audio, never real end-user recordings."""
    if not config.enabled:
        return HumeExpressionResult(available=False, error="HumeConfig.enabled is False")

    api_key = os.environ.get(config.write_api_key_env_var)
    if not api_key:
        return HumeExpressionResult(available=False, error=f"{config.write_api_key_env_var} not set")

    try:
        measurements = asyncio.run(_stream_and_collect(samples, sr, api_key))
    except Exception as exc:
        logger.warning("Hume expression measurement failed: %s", exc)
        return HumeExpressionResult(available=False, error=str(exc))

    if not measurements:
        return HumeExpressionResult(available=False, error="no measurements received")

    return HumeExpressionResult(
        available=True,
        top_expressions=_average_scores(measurements, "expressions", top_n),
        top_voice_attributes=_average_scores(measurements, "voice_attributes", top_n),
        num_utterances=len({m["utterance_id"] for m in measurements}),
        num_measurements=len(measurements),
    )
