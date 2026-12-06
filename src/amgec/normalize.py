"""Cleaning & normalization for Amharic text.

Design decision (see README): training TARGETS keep standard orthography.
We only remove true noise here (URLs, emoji, Latin junk, broken punctuation,
spacing, character floods). Homophone collapsing lives in
`fidel.collapse_homophones` and is used only for lookups/detection.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field

from . import fidel

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_MENTION = re.compile(r"[@#]\w+")
_HTML = re.compile(r"<[^>]+>|&[a-z]+;")
_SPACES = re.compile(r"[ \t ​-‏  ﻿]+")

# Punctuation variants -> standard Ethiopic forms
_PUNCT_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\s*(::|፡፡|፡\s*፡|:\s*:)\s*"), f"{fidel.FULL_STOP} "),  # :: -> ።
    (re.compile(r"\s*።+\s*"), f"{fidel.FULL_STOP} "),                     # ።። -> ።
    (re.compile(r"\s*፣+\s*"), f"{fidel.COMMA} "),
    (re.compile(r"\s*፤\s*"), f"{fidel.SEMICOLON} "),
    (re.compile(r"\s*[,،]\s*(?=\S)"), f"{fidel.COMMA} "),                   # Latin comma between words
    (re.compile(r"\s*፧\s*"), "? "),
    (re.compile(r"\s*\?+\s*"), "? "),
    (re.compile(r"\s*!+\s*"), "! "),
    (re.compile(r"\s*፡\s*"), " "),          # old-style word separator -> space
]

# 3+ repeats of the same letter -> 1 (e.g. በጣምምም -> በጣም)
_FLOOD = re.compile(r"([ሀ-፿])\1{2,}")
# Characters we keep: Ethiopic, digits, basic punctuation, quotes, brackets, %
_ALLOWED = re.compile(r"[^ሀ-᎟ⶀ-⷟0-9 \?\!\.\-\(\)\"'«»“”‘’%/]")


def ethiopic_ratio(text: str) -> float:
    letters = [c for c in text if not c.isspace()]
    if not letters:
        return 0.0
    return sum(fidel.is_ethiopic(c) for c in letters) / len(letters)


def clean_text(text: str) -> str:
    """Normalize one document/paragraph. Keeps standard spelling."""
    text = unicodedata.normalize("NFC", text)
    text = _HTML.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    for pat, rep in _PUNCT_RULES:
        text = pat.sub(rep, text)
    text = _FLOOD.sub(r"\1", text)
    # drop Latin words (code-switching) — they are out of scope for the targets
    text = re.sub(r"\b[A-Za-z][A-Za-z'\-]*\b", " ", text)
    text = _ALLOWED.sub(" ", text)
    text = _SPACES.sub(" ", text)
    # tidy space before punctuation
    text = re.sub(r"\s+([።፣፤?!])", r"\1", text)
    return text.strip()


_SENT_SPLIT = re.compile(r"(?<=[።?!])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]


@dataclass
class SentenceFilter:
    min_words: int = 3
    max_words: int = 60
    min_ethiopic_ratio: float = 0.85
    _seen: set = field(default_factory=set)
    stats: dict = field(default_factory=lambda: {
        "kept": 0, "too_short": 0, "too_long": 0, "not_amharic": 0, "duplicate": 0})

    def __call__(self, sent: str) -> bool:
        n = len(sent.split())
        if n < self.min_words:
            self.stats["too_short"] += 1
            return False
        if n > self.max_words:
            self.stats["too_long"] += 1
            return False
        if ethiopic_ratio(sent) < self.min_ethiopic_ratio:
            self.stats["not_amharic"] += 1
            return False
        h = hashlib.md5(sent.encode()).hexdigest()
        if h in self._seen:
            self.stats["duplicate"] += 1
            return False
        self._seen.add(h)
        self.stats["kept"] += 1
        return True


def ensure_final_punct(sent: str) -> str:
    return sent if sent[-1] in fidel.SENTENCE_END else sent + fidel.FULL_STOP


def clean_document(text: str, filt: SentenceFilter | None = None) -> list[str]:
    """Raw document -> list of clean, filtered sentences."""
    filt = filt or SentenceFilter()
    out = []
    for para in text.split("\n"):
        for s in split_sentences(clean_text(para)):
            s = ensure_final_punct(s)
            if filt(s):
                out.append(s)
    return out
