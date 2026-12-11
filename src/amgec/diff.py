"""Word-level differences between an input sentence and its correction.

Used to highlight corrections in the web app and to classify mistakes in the
error analysis.
"""
from __future__ import annotations

import difflib
from dataclasses import asdict, dataclass

from . import fidel


@dataclass
class Edit:
    kind: str        # replace | insert | delete
    before: str      # original words ("" for insert)
    after: str       # corrected words ("" for delete)
    label: str       # human-readable error category

    def to_dict(self) -> dict:
        return asdict(self)


def _classify(before: str, after: str) -> str:
    """Best-guess error category for one edit (used for display/analysis)."""
    if not before:
        return "inserted word"
    if not after:
        return "removed word"
    b, a = before.replace(" ", ""), after.replace(" ", "")
    if b == a:
        return "spacing (split/merge)"
    strip = "።፣፤?!.:"
    if b.strip(strip) == a.strip(strip):
        return "punctuation"
    if len(b) == len(a):
        diffs = [(x, y) for x, y in zip(b, a) if x != y]
        if len(diffs) == 1:
            x, y = diffs[0]
            if y in fidel.homophone_alternatives(x):
                return "homophone"
            sx, sy = fidel.split(x), fidel.split(y)
            if sx and sy and sx[0] == sy[0]:
                return "vowel"
            if y in fidel.keyboard_neighbours(x):
                return "typo"
        if len(diffs) == 2 and sorted(b) == sorted(a):
            return "typo"
    if fidel.collapse_homophones(b) == fidel.collapse_homophones(a):
        return "homophone"
    if abs(len(b) - len(a)) == 1:
        return "typo"
    return "word form"


def _opcodes(src: list[str], out: list[str]):
    """difflib opcodes, with same-length replace blocks split word by word."""
    sm = difflib.SequenceMatcher(a=src, b=out, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "replace" and i2 - i1 == j2 - j1:
            for k in range(i2 - i1):
                same = src[i1 + k] == out[j1 + k]
                yield ("equal" if same else "replace", i1 + k, i1 + k + 1, j1 + k, j1 + k + 1)
        else:
            yield op, i1, i2, j1, j2


def word_edits(source: str, corrected: str) -> list[Edit]:
    src, out = source.split(), corrected.split()
    edits = []
    for op, i1, i2, j1, j2 in _opcodes(src, out):
        if op == "equal":
            continue
        before, after = " ".join(src[i1:i2]), " ".join(out[j1:j2])
        edits.append(Edit(op, before, after, _classify(before, after)))
    return edits


def highlight_spans(source: str, corrected: str) -> list[tuple[str, str | None]]:
    """(text, label) pairs for gr.HighlightedText: corrected text with edits labelled."""
    src, out = source.split(), corrected.split()
    spans: list[tuple[str, str | None]] = []
    for op, i1, i2, j1, j2 in _opcodes(src, out):
        if op == "equal":
            spans.append((" ".join(out[j1:j2]) + " ", None))
        elif op == "delete":
            spans.append(("⌫" + " ".join(src[i1:i2]) + " ", "removed word"))
        else:
            before = " ".join(src[i1:i2])
            spans.append((" ".join(out[j1:j2]) + " ", _classify(before, " ".join(out[j1:j2]))))
    return spans
