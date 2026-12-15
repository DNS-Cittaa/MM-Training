import _common
from _common import header, load_transcript, stage_status

from backend.models.semantic.word_frequency import analyze_word_frequency

header("10 - negative/positive word frequency (real transcript)")

transcript_text = load_transcript()

if not transcript_text:
    print("no cached transcript found - run 06_language_id_and_asr.py first")
    stage_status("SKIP", "no transcript available (run stage 06 first)")
else:
    result = analyze_word_frequency(transcript_text)

    print(f"total words tokenized: {result.total_words}")
    print(f"negative word occurrences: {result.negative_total}")
    print("top negative words:")
    for word, count in result.top_negative(6):
        print(f"  {word}: {count}")

    print(f"positive word occurrences: {result.positive_total}")
    print("top positive words:")
    for word, count in result.top_positive(6):
        print(f"  {word}: {count}")

    ok = result.total_words > 0
    stage_status("PASS" if ok else "FAIL", "" if ok else "no words tokenized from transcript")
