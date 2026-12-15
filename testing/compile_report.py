"""Reads every stage log in a run directory and compiles REPORT.md,
including an auto-generated plain-language summary paragraph and a
negative/positive word-frequency breakdown.

The summary is template-generated from values regex-extracted out of
each stage's own print output — not an LLM-written summary. It only
states what it could actually parse; missing values are omitted rather
than guessed.

Usage: python3 compile_report.py output/<timestamp>/
"""

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

STATUS_RE = re.compile(r"^STAGE_STATUS:\s*(PASS|FAIL|SKIP)(?::\s*(.*))?$", re.MULTILINE)

DEPRESSION_LABELS = {0: "no", 1: "mild-moderate", 2: "severe"}
ANXIETY_LABELS = {0: "no", 1: "mild", 2: "moderate", 3: "severe"}


def extract_status(text: str) -> tuple[str, str]:
    match = STATUS_RE.search(text)
    if not match:
        return "UNKNOWN", "no STAGE_STATUS line found - script likely crashed before finishing"
    return match.group(1), match.group(2) or ""


def tail(text: str, n: int = 50) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-n:])


def _search(text: str | None, pattern: str):
    if not text:
        return None
    return re.search(pattern, text)


def _parse_top_words(text: str | None, header_line: str) -> list[tuple[str, int]]:
    if not text:
        return []
    lines = text.splitlines()
    try:
        idx = next(i for i, line in enumerate(lines) if line.strip() == header_line)
    except StopIteration:
        return []
    words = []
    for line in lines[idx + 1 :]:
        match = re.match(r"\s*(\S+):\s*(\d+)", line)
        if not match:
            break
        words.append((match.group(1), int(match.group(2))))
    return words


def build_summary(logs: dict[str, str], counts: dict[str, int], total: int) -> str:
    parts = []

    duration_match = _search(logs.get("01_ingest_gate"), r"duration_s=([\d.]+)")
    passed_match = _search(logs.get("01_ingest_gate"), r"\bpassed=(True|False)")
    if duration_match:
        minutes = float(duration_match.group(1)) / 60
        parts.append(f"This run analyzed a {minutes:.1f}-minute real audio clip.")
    else:
        parts.append("This run analyzed the configured test audio.")
    if passed_match:
        parts.append(
            "It passed the audio-quality gate."
            if passed_match.group(1) == "True"
            else "It FAILED the audio-quality gate - downstream results should not be trusted."
        )

    spoofed_match = _search(logs.get("04_liveness_gate"), r"is_spoofed=(True|False)")
    if spoofed_match:
        parts.append(
            "The liveness/anti-spoof check found no signs of synthetic or replayed audio."
            if spoofed_match.group(1) == "False"
            else "The liveness/anti-spoof check FLAGGED this clip as potentially spoofed."
        )

    dep_match = _search(logs.get("05_kintsugi_dam"), r"'depression':\s*(\d+)")
    anx_match = _search(logs.get("05_kintsugi_dam"), r"'anxiety':\s*(\d+)")
    if dep_match and anx_match:
        dep_level = int(dep_match.group(1))
        anx_level = int(anx_match.group(1))
        parts.append(
            f"The Kintsugi DAM backbone reported {DEPRESSION_LABELS.get(dep_level, dep_level)} "
            f"depression signal and {ANXIETY_LABELS.get(anx_level, anx_level)} anxiety signal "
            "(single-session acoustic screening signal, not a diagnosis)."
        )

    lang_match = _search(logs.get("06_language_id_and_asr"), r"language_code='(\w+)'")
    if lang_match:
        parts.append(f"The detected spoken language was '{lang_match.group(1)}'.")

    sentiment_match = _search(logs.get("07_sentiment"), r"REAL_TRANSCRIPT_SENTIMENT: label=(\w+) score=([\d.]+)")
    if sentiment_match:
        label, score = sentiment_match.group(1), float(sentiment_match.group(2))
        parts.append(f"Overall transcript sentiment came out {label} ({score:.0%} confidence).")

    top_negative = _parse_top_words(logs.get("10_word_frequency"), "top negative words:")
    top_positive = _parse_top_words(logs.get("10_word_frequency"), "top positive words:")
    if top_negative:
        parts.append(
            "The most frequent negative-toned words were "
            + ", ".join(f"'{w}' ({c}x)" for w, c in top_negative) + "."
        )
    if top_positive:
        parts.append(
            "The most frequent positive-toned words were "
            + ", ".join(f"'{w}' ({c}x)" for w, c in top_positive) + "."
        )

    tail_bits = [f"{counts['PASS']}/{total} stages passed"]
    if counts["FAIL"]:
        tail_bits.append(f"{counts['FAIL']} failed")
    if counts["SKIP"]:
        tail_bits.append(f"{counts['SKIP']} skipped")
    parts.append(", ".join(tail_bits) + ".")

    return " ".join(parts)


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: compile_report.py <run_dir>")
        sys.exit(1)

    run_dir = Path(sys.argv[1])
    log_paths = sorted(run_dir.glob("*.log"))
    if not log_paths:
        print("no .log files found in", run_dir)
        sys.exit(1)

    rows = []
    logs_by_stage: dict[str, str] = {}
    for log in log_paths:
        text = log.read_text(errors="replace")
        status, detail = extract_status(text)
        rows.append((log.stem, status, detail, text))
        logs_by_stage[log.stem] = text

    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0, "UNKNOWN": 0}
    for _, status, _, _ in rows:
        counts[status] += 1

    summary = build_summary(logs_by_stage, counts, len(rows))
    top_negative = _parse_top_words(logs_by_stage.get("10_word_frequency"), "top negative words:")
    top_positive = _parse_top_words(logs_by_stage.get("10_word_frequency"), "top positive words:")

    lines = [
        "# Pipeline test report",
        "",
        f"Run: `{run_dir.name}`  ",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Summary",
        "",
        summary,
        "",
        "_Auto-generated from values extracted out of each stage's own output - not an LLM-written summary._",
        "",
    ]

    if top_negative or top_positive:
        lines += ["## Word frequency (real transcript)", ""]
        if top_negative:
            lines.append("**Negative:** " + ", ".join(f"{w} ({c})" for w, c in top_negative))
        if top_positive:
            lines.append("**Positive:** " + ", ".join(f"{w} ({c})" for w, c in top_positive))
        lines.append("")

    lines += [
        "## Stage results",
        "",
        f"**{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped, "
        f"{counts['UNKNOWN']} unknown** out of {len(rows)} stages.",
        "",
        "| Stage | Status | Detail |",
        "|---|---|---|",
    ]
    for name, status, detail, _ in rows:
        lines.append(f"| {name} | {status} | {detail} |")

    lines.append("")
    lines.append("## Stage output (last 50 lines each)")
    for name, status, _, text in rows:
        lines.append("")
        lines.append(f"### {name} - {status}")
        lines.append("```")
        lines.append(tail(text))
        lines.append("```")

    out_path = run_dir / "REPORT.md"
    out_path.write_text("\n".join(lines))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
