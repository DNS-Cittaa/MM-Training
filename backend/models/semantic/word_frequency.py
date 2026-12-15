"""Negative/positive word-frequency analysis on a transcript.

A lightweight, open-word-list stand-in for LIWC-22's negative-emotion /
positive-emotion word categories. This project has a LIWC-22 license
(see project notes), but LIWC's desktop app/API isn't reachable from
this environment to call programmatically — this module gives the same
*shape* of signal (word counts by category) from a small, hand-curated,
openly-known word list, not LIWC's proprietary dictionary. Swap it for
real LIWC-22 output wherever that becomes available; don't mistake this
for a validated psycholinguistic instrument in the meantime.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

# Small curated core set, not an exhaustive lexicon (cf. published
# general-sentiment word lists like Hu & Liu's Opinion Lexicon or the
# NRC Word-Emotion Lexicon, which this deliberately does not reproduce
# wholesale). Single tokens only — the tokenizer below doesn't do
# multi-word phrase matching.
NEGATIVE_WORDS = {
    "bad", "sad", "angry", "hate", "hurt", "afraid", "scared", "worried",
    "anxious", "depressed", "hopeless", "worthless", "tired", "exhausted",
    "lonely", "stressed", "upset", "cry", "crying", "fear", "pain",
    "awful", "terrible", "horrible", "miserable", "nervous", "guilty",
    "ashamed", "frustrated", "annoyed", "disgusted", "insane", "nightmare",
    "issue", "issues", "problem", "problems", "wrong", "broken", "fight",
    "fighting", "argue", "arguing", "dark", "dry", "irrelevant",
}
POSITIVE_WORDS = {
    "happy", "love", "loved", "loving", "grateful", "great", "amazing",
    "wonderful", "good", "glad", "joy", "joyful", "excited", "hope",
    "hopeful", "calm", "relaxed", "confident", "proud", "peace",
    "peaceful", "beautiful", "fun", "funny", "smile", "smiling", "laugh",
    "laughing", "thankful", "blessed", "best", "perfect", "awesome",
    "brilliant", "fantastic", "enjoy", "enjoyed", "enjoying", "king",
}

_TOKEN_RE = re.compile(r"[a-zA-Z']+")


@dataclass
class WordFrequencyResult:
    negative_counts: dict[str, int]
    positive_counts: dict[str, int]
    negative_total: int
    positive_total: int
    total_words: int

    def top_negative(self, n: int = 6) -> list[tuple[str, int]]:
        return Counter(self.negative_counts).most_common(n)

    def top_positive(self, n: int = 6) -> list[tuple[str, int]]:
        return Counter(self.positive_counts).most_common(n)


def analyze_word_frequency(transcript_text: str) -> WordFrequencyResult:
    tokens = _TOKEN_RE.findall(transcript_text.lower())

    neg_counter = Counter(t for t in tokens if t in NEGATIVE_WORDS)
    pos_counter = Counter(t for t in tokens if t in POSITIVE_WORDS)

    return WordFrequencyResult(
        negative_counts=dict(neg_counter),
        positive_counts=dict(pos_counter),
        negative_total=sum(neg_counter.values()),
        positive_total=sum(pos_counter.values()),
        total_words=len(tokens),
    )
