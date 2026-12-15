"""Two speech-representation backbones for the biomarker heads, run side
by side per your request so their outputs can be compared before
picking one:

  - emotion2vec (iic/emotion2vec_plus_base via FunASR): current,
    actively maintained, native PyTorch. Ships its own 9-class emotion
    classifier alongside the embedding.
  - TRILLsson (Google, TensorFlow Hub): matches the original diagram,
    but stale (~2022-2023) and pulls in TensorFlow alongside the rest of
    this PyTorch-based stack. Embedding only — no native classifier.

NOTE: the TRILLsson call signature below is built from published usage
patterns in Google's own research repo, not verified against a live
call in this environment (TensorFlow + TF-Hub download was judged too
heavy to pull down alongside everything else being verified this pass).
Confirm the exact input tensor shape against a real call before trusting
it further than a prototype.
"""

from __future__ import annotations

import logging

import numpy as np

from backend.models.common.config import EmbeddingBackboneConfig
from backend.models.common.schemas import EmbeddingOutput

logger = logging.getLogger(__name__)

_emotion2vec_model = None
_trillsson_model = None


def _get_emotion2vec_model(model_id: str):
    global _emotion2vec_model
    if _emotion2vec_model is None:
        from funasr import AutoModel

        _emotion2vec_model = AutoModel(model=model_id)
    return _emotion2vec_model


def run_emotion2vec(samples: np.ndarray, sr: int, config: EmbeddingBackboneConfig) -> EmbeddingOutput:
    try:
        if sr != 16000:
            raise ValueError(f"emotion2vec expects 16kHz audio, got {sr}Hz")

        model = _get_emotion2vec_model(config.emotion2vec_model_id)
        results = model.generate(
            samples, granularity="utterance", extract_embedding=True
        )
        result = results[0] if isinstance(results, list) else results

        labels = result.get("labels", [])
        scores = result.get("scores", [])
        emotion_scores = dict(zip(labels, [float(s) for s in scores])) if labels else None
        top_label = max(emotion_scores, key=emotion_scores.get) if emotion_scores else None

        embedding = result.get("feats")
        embedding_list = embedding.tolist() if embedding is not None else None

        return EmbeddingOutput(
            backbone="emotion2vec",
            embedding=embedding_list,
            native_emotion_label=top_label,
            native_emotion_scores=emotion_scores,
        )
    except Exception as exc:
        logger.warning("emotion2vec inference failed: %s", exc)
        return EmbeddingOutput(backbone="emotion2vec", embedding=None)


def _get_trillsson_model(tfhub_handle: str):
    global _trillsson_model
    if _trillsson_model is None:
        import tensorflow_hub as hub

        _trillsson_model = hub.KerasLayer(tfhub_handle)
    return _trillsson_model


def run_trillsson(samples: np.ndarray, sr: int, config: EmbeddingBackboneConfig) -> EmbeddingOutput:
    try:
        if sr != 16000:
            raise ValueError(f"TRILLsson expects 16kHz audio, got {sr}Hz")

        import tensorflow as tf

        model = _get_trillsson_model(config.trillsson_tfhub_handle)
        audio_tensor = tf.convert_to_tensor(samples[np.newaxis, :], dtype=tf.float32)
        output = model(audio_tensor)
        embedding = output["embedding"] if isinstance(output, dict) else output
        embedding_np = embedding.numpy().squeeze()

        return EmbeddingOutput(backbone="trillsson", embedding=embedding_np.tolist())
    except Exception as exc:
        logger.warning("TRILLsson inference failed: %s", exc)
        return EmbeddingOutput(backbone="trillsson", embedding=None)


def run_embedding_backbones(
    samples: np.ndarray, sr: int, config: EmbeddingBackboneConfig
) -> list[EmbeddingOutput]:
    outputs = []
    if config.use_emotion2vec:
        outputs.append(run_emotion2vec(samples, sr, config))
    if config.use_trillsson:
        outputs.append(run_trillsson(samples, sr, config))
    return outputs
