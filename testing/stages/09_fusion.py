import _common
from _common import header, stage_status

from backend.models.common.config import FusionConfig
from backend.models.common.schemas import (
    Disorder,
    DisorderScore,
    NonSemanticSignals,
    SemanticSignals,
    SentimentResult,
    TranscriptResult,
)
from backend.models.fusion.fusion import fuse_scores

header("09 - fusion (acoustic-primary + sentiment-boost)")

# Representative real outputs from a prior full manual run (Kintsugi
# depression=1/anxiety=2, real transcript sentiment=negative), reused
# here so this stage tests fusion.py in isolation without re-running
# every heavy model every time.
depression = DisorderScore(
    disorder=Disorder.DEPRESSION, probability=None, raw_score=None, severity_level=1,
    confidence=0.8, abstain=False, abstain_reason=None, is_adjunct_only=False,
    confounds=[], model_provenance="KintsugiHealth/dam (Apache 2.0)",
)
anxiety = DisorderScore(
    disorder=Disorder.ANXIETY, probability=None, raw_score=None, severity_level=2,
    confidence=0.8, abstain=False, abstain_reason=None, is_adjunct_only=False,
    confounds=[], model_provenance="KintsugiHealth/dam (Apache 2.0)",
)
bipolar = DisorderScore(
    disorder=Disorder.BIPOLAR_STATE, probability=None, raw_score=0.3, severity_level=None,
    confidence=0.6, abstain=False, abstain_reason=None, is_adjunct_only=True,
    confounds=[], model_provenance="heuristic baseline-deviation",
)

non_semantic = NonSemanticSignals(
    features=None,
    disorder_scores={Disorder.DEPRESSION: depression, Disorder.ANXIETY: anxiety, Disorder.BIPOLAR_STATE: bipolar},
    embeddings=[],
    biomarkers=None,
)
semantic = SemanticSignals(
    transcript=TranscriptResult(text="...", language_code="en"),
    sentiment=SentimentResult(label="negative", score=0.42, model_provenance="cardiffnlp/twitter-xlm-roberta-base-sentiment"),
)

try:
    fused = fuse_scores(non_semantic, semantic, FusionConfig())
    for disorder, score in fused.items():
        print(f"{disorder}: severity_level={score.severity_level} raw_score={score.raw_score} provenance={score.model_provenance}")

    ok = True
    problems = []
    # Continuous-score head (bipolar) should get a numeric sentiment boost.
    if fused[Disorder.BIPOLAR_STATE].raw_score is None:
        ok = False
        problems.append("bipolar raw_score unexpectedly None after fusion")
    # Quantized-bucket head (depression) should get a note, not a fabricated numeric blend.
    if "sentiment corroboration" not in fused[Disorder.DEPRESSION].model_provenance:
        ok = False
        problems.append("depression provenance missing expected sentiment-corroboration note")

    stage_status("PASS" if ok else "FAIL", "; ".join(problems))
except Exception as exc:
    print("EXCEPTION:", repr(exc))
    stage_status("FAIL", str(exc))
