import _common
from _common import get_trimmed_clip_path, header, save_transcript, stage_status, timer

from backend.models.common.audio_quality import load_audio_mono16k
from backend.models.common.config import LanguageIdConfig
from backend.models.common.language_id import detect_language
from backend.models.semantic.asr import transcribe
from backend.models.semantic.language_refine import refine_language

header("06 - language ID, Whisper ASR, IndicLID refinement")

# Smaller checkpoint than the large-v3 production default (see
# common/config.py:SemanticConfig) purely for test-suite speed.
WHISPER_MODEL = "tiny"

path = get_trimmed_clip_path()
samples, sr = load_audio_mono16k(path, 16000)

ok = True
problems = []
lang = None
transcript = None

try:
    with timer() as t:
        lang = detect_language(samples, sr, LanguageIdConfig(), WHISPER_MODEL)
    print("language:", lang)
    print(f"  elapsed: {t.elapsed:.1f}s")
    if lang.language_code is None:
        ok = False
        problems.append("language detection returned no result")
except Exception as exc:
    print("EXCEPTION (language id):", repr(exc))
    ok = False
    problems.append(f"language id crashed: {exc}")

if lang is not None:
    try:
        with timer() as t:
            transcript = transcribe(samples, lang.language_code, WHISPER_MODEL)
        print()
        print("transcript (first 500 chars):")
        print(transcript.text[:500] if transcript else None)
        print(f"  elapsed: {t.elapsed:.1f}s")
        if not transcript or not transcript.text.strip():
            ok = False
            problems.append("ASR returned an empty transcript")
        else:
            save_transcript(transcript.text)
    except Exception as exc:
        print("EXCEPTION (asr):", repr(exc))
        ok = False
        problems.append(f"asr crashed: {exc}")

if transcript is not None and transcript.text.strip():
    try:
        refined = refine_language(transcript.text, lang)
        print()
        print("IndicLID refinement:", refined)
        if not refined.refined_by_indiclid:
            print("  (not refined - expected unless IndicLID's manual repo setup is present; see semantic/language_refine.py)")
    except Exception as exc:
        # Not fatal to the stage: IndicLID's manual-setup requirement is
        # documented, and refine_language() is supposed to fall back
        # gracefully - this just surfaces if that fallback itself broke.
        print("EXCEPTION (indiclid refine, non-fatal):", repr(exc))

print()
stage_status("PASS" if ok else "FAIL", "; ".join(problems))
