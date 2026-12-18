"""Synthetic error generator for Amharic GEC.

Takes a clean sentence and returns (noisy_sentence, ops) where `ops` lists the
error types applied — used later for per-error-type evaluation.

Error families
--------------
homophone   ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ, ጸ/ፀ (+ ሀ=ሃ, አ=ኣ ...)
vowel       wrong vowel order, mostly 1st<->6th (ሰ/ስ, በ/ብ)
keyboard    neighbouring consonant key on a phonetic (SERA) keyboard
delete      drop one letter
duplicate   double one letter
transpose   swap two adjacent letters
split       wrongly split a word in two
merge       wrongly join two words
punct       drop / corrupt ። and ፣
morph       light morphology noise: drop object marker -ን, swap common
            suffixes (plural -ዎች/-ኦች, definite -ው/-ዋ/-ቱ/-ቷ)
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from . import fidel

DEFAULT_WEIGHTS: dict[str, float] = {
    "homophone": 0.25,
    "vowel": 0.18,
    "keyboard": 0.10,
    "delete": 0.08,
    "duplicate": 0.05,
    "transpose": 0.05,
    "split": 0.07,
    "merge": 0.07,
    "punct": 0.07,
    "morph": 0.08,
}

# suffix swap table for "morph" errors (gender/number/definiteness confusion)
_SUFFIX_SWAPS: list[tuple[str, list[str]]] = [
    ("ዎች", ["ኦች", "ች"]),
    ("ኦች", ["ዎች"]),
    ("ቱ", ["ቷ", "ው"]),
    ("ቷ", ["ቱ", "ዋ"]),
    ("ው", ["ዋ"]),
    ("ዋ", ["ው"]),
    ("ቸው", ["ው", "ቹ"]),
]


@dataclass
class NoiseConfig:
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    error_rate: float = 0.12       # expected edits per word
    max_edits: int = 4
    clean_prob: float = 0.15       # fraction of sentences left untouched
    min_word_len: int = 2          # don't corrupt 1-letter words


class NoiseGenerator:
    def __init__(self, config: NoiseConfig | None = None, seed: int | None = None):
        self.cfg = config or NoiseConfig()
        self.rng = random.Random(seed)
        self._ops = {
            "homophone": self._homophone, "vowel": self._vowel,
            "keyboard": self._keyboard, "delete": self._delete,
            "duplicate": self._duplicate, "transpose": self._transpose,
            "split": self._split, "merge": self._merge,
            "punct": self._punct, "morph": self._morph,
        }
        unknown = set(self.cfg.weights) - set(self._ops)
        if unknown:
            raise ValueError(f"unknown error types: {unknown}")

    # ------------------------------------------------------------------ api
    def __call__(self, sentence: str) -> tuple[str, list[str]]:
        words = sentence.split()
        if not words or self.rng.random() < self.cfg.clean_prob:
            return sentence, []
        lam = max(1.0, self.cfg.error_rate * len(words))
        n_edits = min(self.cfg.max_edits, max(1, self._poisson(lam)))
        names = list(self.cfg.weights)
        probs = [self.cfg.weights[n] for n in names]
        applied: list[str] = []
        attempts = 0
        while len(applied) < n_edits and attempts < n_edits * 6:
            attempts += 1
            op = self.rng.choices(names, probs)[0]
            new = self._ops[op](words)
            if new is not None:
                new = [w for w in new if w]  # a delete can empty a 1-letter word
            if new and new != words:
                words = new
                applied.append(op)
        noisy = " ".join(words)
        return (noisy, applied) if noisy != sentence else (sentence, [])

    # -------------------------------------------------------------- helpers
    def _poisson(self, lam: float) -> int:
        # Knuth; lam is small
        import math
        L, k, p = math.exp(-lam), 0, 1.0
        while True:
            p *= self.rng.random()
            if p <= L:
                return k
            k += 1

    def _pick_word(self, words, pred=None) -> int | None:
        idx = [i for i, w in enumerate(words)
               if len(w.rstrip("።፣፤?!")) >= self.cfg.min_word_len
               and (pred is None or pred(w))]
        return self.rng.choice(idx) if idx else None

    @staticmethod
    def _split_punct(w: str) -> tuple[str, str]:
        core = w.rstrip("።፣፤?!")
        return core, w[len(core):]

    def _char_sub(self, words, alt_fn):
        cand = []
        for i, w in enumerate(words):
            for j, ch in enumerate(w):
                if alt_fn(ch):
                    cand.append((i, j))
        if not cand:
            return None
        i, j = self.rng.choice(cand)
        w = words[i]
        new_ch = self.rng.choice(alt_fn(w[j]))
        out = list(words)
        out[i] = w[:j] + new_ch + w[j + 1:]
        return out

   
