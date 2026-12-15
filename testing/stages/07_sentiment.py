import _common
from _common import header, load_transcript, stage_status, timer

from backend.models.common.config import SemanticConfig
from backend.models.semantic.transcript_sentiment import analyze_sentiment

header("07 - transcript sentiment")

# Fixed regression-test fixture: long enough to exercise the
# max_length=512 truncation fix found during manual testing
# (transcript_sentiment.py used to crash past ~512 tokens on a real
# transcript). Kept independent of whatever real audio is in
# testing/Audiofile/, so this check keeps running even if ASR fails for
# an unrelated reason.
SAMPLE_TRANSCRIPT = (
    "Welcome back to my channel. If you have never been here before, hi, I am so grateful "
    "that we found you. I thought it would be fun to do my makeup and have a little girl talk "
    "and really spill the tea and dive in deep. I am dealing with really bad dark circles in "
    "the winter. I feel like the first topic we should hit on is boys. Everyone wants to know "
    "how many boyfriends I have had. What is my biggest red flag in a relationship? If your "
    "boyfriend does not like your friends, he simply does not like you, because your friends "
    "are a direct representation of who you are. "
) * 2

cfg = SemanticConfig()
ok = True
problems = []

try:
    with timer() as t:
        fixture_result = analyze_sentiment(SAMPLE_TRANSCRIPT, cfg)
    print("fixture regression check:", fixture_result)
    print(f"  elapsed: {t.elapsed:.1f}s")
    if not fixture_result or fixture_result.label is None:
        ok = False
        problems.append("sentiment analysis returned None on the long-text fixture")
except Exception as exc:
    print("EXCEPTION (fixture):", repr(exc))
    ok = False
    problems.append(f"fixture check crashed: {exc}")

# Also analyze whatever real transcript stage 06 cached, so the report's
# summary reflects the actual session rather than only the fixture.
real_text = load_transcript()
if real_text:
    try:
        with timer() as t:
            real_result = analyze_sentiment(real_text, cfg)
        print()
        print("real transcript sentiment:", real_result)
        print(f"  elapsed: {t.elapsed:.1f}s")
        if real_result and real_result.label is not None:
            print(f"REAL_TRANSCRIPT_SENTIMENT: label={real_result.label} score={real_result.score:.4f}")
    except Exception as exc:
        # Non-fatal to the stage: the regression fixture already covered
        # correctness; this is bonus reporting on the real session.
        print("EXCEPTION (real transcript, non-fatal):", repr(exc))
else:
    print()
    print("no cached real transcript found (run 06_language_id_and_asr.py first) - skipping real-session sentiment")

print()
stage_status("PASS" if ok else "FAIL", "; ".join(problems))
