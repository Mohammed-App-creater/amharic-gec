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

   
 # ------------------------------------------------------------ error ops
    def _homophone(self, words):
        return self._char_sub(words, fidel.homophone_alternatives)

    def _vowel(self, words):
        return self._char_sub(words, fidel.vowel_alternatives)

    def _keyboard(self, words):
        return self._char_sub(words, fidel.keyboard_neighbours)

    def _delete(self, words):
        i = self._pick_word(words, lambda w: len(self._split_punct(w)[0]) >= 3)
        if i is None:
            return None
        core, p = self._split_punct(words[i])
        j = self.rng.randrange(len(core))
        out = list(words)
        out[i] = core[:j] + core[j + 1:] + p
        return out

    def _duplicate(self, words):
        i = self._pick_word(words)
        if i is None:
            return None
        core, p = self._split_punct(words[i])
        j = self.rng.randrange(len(core))
        out = list(words)
        out[i] = core[:j + 1] + core[j] + core[j + 1:] + p
        return out

    def _transpose(self, words):
        i = self._pick_word(words, lambda w: len(self._split_punct(w)[0]) >= 3)
        if i is None:
            return None
        core, p = self._split_punct(words[i])
        j = self.rng.randrange(len(core) - 1)
        if core[j] == core[j + 1]:
            return None
        out = list(words)
        out[i] = core[:j] + core[j + 1] + core[j] + core[j + 2:] + p
        return out

    def _split(self, words):
        i = self._pick_word(words, lambda w: len(self._split_punct(w)[0]) >= 4)
        if i is None:
            return None
        core, p = self._split_punct(words[i])
        j = self.rng.randrange(1, len(core) - 1)
        out = list(words)
        out[i:i + 1] = [core[:j], core[j:] + p]
        return out

    def _merge(self, words):
        idx = [i for i in range(len(words) - 1)
               if words[i] and words[i + 1] and words[i][-1] not in "።፣፤?!"]
        if not idx:
            return None
        i = self.rng.choice(idx)
        out = list(words)
        out[i:i + 2] = [words[i] + words[i + 1]]
        return out

    def _punct(self, words):
        out = list(words)
        last = out[-1]
        choice = self.rng.random()
        if last.endswith(fidel.FULL_STOP) and choice < 0.5:
            r = self.rng.random()
            if r < 0.5:
                out[-1] = last[:-1]                    # drop ።
            elif r < 0.8:
                out[-1] = last[:-1] + "::"             # :: instead of ።
            else:
                out[-1] = last[:-1] + "."              # Latin full stop
            return out
        commas = [i for i, w in enumerate(out) if w.endswith(fidel.COMMA)]
        if commas:
            i = self.rng.choice(commas)
            out[i] = out[i][:-1]                       # drop ፣
            return out
        return None

    def _morph(self, words):
        # (a) drop accusative -ን
        def has_n(w):
            c, _ = self._split_punct(w)
            return len(c) >= 3 and c.endswith("ን")
        # (b) suffix swap
        def has_suffix(w):
            c, _ = self._split_punct(w)
            return any(len(c) > len(s) + 1 and c.endswith(s) for s, _ in _SUFFIX_SWAPS)

        cands = [("n", i) for i, w in enumerate(words) if has_n(w)]
        cands += [("s", i) for i, w in enumerate(words) if has_suffix(w)]
        if not cands:
            return None
        kind, i = self.rng.choice(cands)
        core, p = self._split_punct(words[i])
        out = list(words)
        if kind == "n":
            out[i] = core[:-1] + p
        else:
            for suf, alts in _SUFFIX_SWAPS:
                if core.endswith(suf) and len(core) > len(suf) + 1:
                    out[i] = core[: -len(suf)] + self.rng.choice(alts) + p
                    break
        return out
