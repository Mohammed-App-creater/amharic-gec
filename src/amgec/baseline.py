"""SymSpell dictionary baseline for Amharic spelling correction.

A classic, non-neural spell checker: it knows which words exist (from the
training corpus) and replaces each unknown word with the closest known word
(edit distance <= 2). It also tries to split merged words and join split
words. It has no idea of context or grammar, which is exactly why it is a
useful comparison point for the mT5 model.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable

_PUNCT = "።፣፤?!.:\"'«»“”"


def _strip(w: str) -> tuple[str, str, str]:
    core = w.strip(_PUNCT)
    if not core:
        return "", w, ""
    start = w.index(core[0])
    return w[:start], core, w[start + len(core):]


class SymSpellCorrector:
    def __init__(self, max_edit: int = 2, min_count: int = 3):
        from symspellpy import SymSpell
        self.max_edit = max_edit
        self.min_count = min_count
        self.sym = SymSpell(max_dictionary_edit_distance=max_edit, prefix_length=7)
        self.vocab: Counter = Counter()

    # ------------------------------------------------------------------ build
    def fit(self, sentences: Iterable[str]) -> "SymSpellCorrector":
        for s in sentences:
            for w in s.split():
                core = _strip(w)[1]
                if core:
                    self.vocab[core] += 1
        for w, c in self.vocab.items():
            if c >= self.min_count:
                self.sym.create_dictionary_entry(w, c)
        return self

    def known(self, w: str) -> bool:
        return self.vocab.get(w, 0) >= self.min_count

    # ---------------------------------------------------------------- correct
    def _fix_word(self, core: str) -> str:
        from symspellpy import Verbosity
        if self.known(core):
            return core
        sugg = self.sym.lookup(core, Verbosity.CLOSEST, max_edit_distance=self.max_edit)
        best = sugg[0].term if sugg else None
        # merged words: "ብኝአውቃለሁ" -> "ብኝ አውቃለሁ"
        if len(core) >= 4:
            seg = self.sym.word_segmentation(core, max_edit_distance=0)
            parts = seg.corrected_string.split()
            if len(parts) > 1 and all(self.known(p) for p in parts):
                if not sugg or sugg[0].distance > 1:
                    return " ".join(parts)
        return best or core

    def correct(self, sentence: str) -> str:
        words = sentence.split()
        out: list[str] = []
        i = 0
        while i < len(words):
            pre, core, post = _strip(words[i])
            # split words: "አ ውሮፓ" -> "አውሮፓ" when the joined form is a known word
            if core and i + 1 < len(words) and not self.known(core):
                pre2, core2, post2 = _strip(words[i + 1])
                if not post and not pre2 and self.known(core + core2):
                    out.append(pre + core + core2 + post2)
                    i += 2
                    continue
            out.append(pre + self._fix_word(core) + post if core else words[i])
            i += 1
        return " ".join(out)

    def correct_sentences(self, sentences: list[str]) -> list[str]:
        return [self.correct(s) for s in sentences]
