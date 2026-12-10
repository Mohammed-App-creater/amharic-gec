"""Evaluation metrics for Amharic grammar/spelling correction.

All functions take parallel lists: sources (noisy input), predictions (model
output) and references (gold clean text).

- exact_match      share of sentences corrected perfectly
- cer / wer        character / word error rate of predictions vs references
- error_reduction  how much of the input's character error the system removed
                   (1.0 = fixed everything, 0 = no better than input, <0 = made it worse)
- chrf             chrF++ (sacrebleu), the assignment's suggested metric
- word_prf         word-level precision / recall / F0.5 of *edits*: did the
                   system change the right words, and only those?  F0.5 weights
                   precision higher, as is standard for GEC (a wrong "fix" is
                   worse than a missed one).
"""
from __future__ import annotations

from collections import Counter


def _levenshtein(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(predictions: list[str], references: list[str]) -> float:
    errs = sum(_levenshtein(p, r) for p, r in zip(predictions, references))
    return errs / max(1, sum(len(r) for r in references))


def wer(predictions: list[str], references: list[str]) -> float:
    errs = sum(_levenshtein(p.split(), r.split()) for p, r in zip(predictions, references))
    return errs / max(1, sum(len(r.split()) for r in references))


def exact_match(predictions: list[str], references: list[str]) -> float:
    return sum(p.strip() == r.strip() for p, r in zip(predictions, references)) / max(1, len(references))


def error_reduction(sources, predictions, references) -> float:
    before = cer(sources, references)
    after = cer(predictions, references)
    return (before - after) / before if before else 0.0


def chrf(predictions: list[str], references: list[str]) -> float:
    try:
        import sacrebleu
    except ImportError:
        return float("nan")
    return sacrebleu.corpus_chrf(predictions, [references], word_order=2).score


def _edits(src: str, other: str) -> Counter:
    """Multiset of (wrong_word -> word) changes between two sentences."""
    s, o = Counter(src.split()), Counter(other.split())
    removed, added = s - o, o - s
    return Counter({("-", w): c for w, c in removed.items()}) + \
        Counter({("+", w): c for w, c in added.items()})


def word_prf(sources, predictions, references, beta: float = 0.5) -> dict:
    tp = fp = fn = 0
    for s, p, r in zip(sources, predictions, references):
        sys_e, gold_e = _edits(s, p), _edits(s, r)
        hit = sys_e & gold_e
        tp += sum(hit.values())
        fp += sum((sys_e - hit).values())
        fn += sum((gold_e - hit).values())
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    b2 = beta * beta
    f = (1 + b2) * prec * rec / (b2 * prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, f"f{beta:g}": f}


def evaluate(sources, predictions, references) -> dict:
    out = {
        "exact_match": exact_match(predictions, references),
        "cer_input": cer(sources, references),
        "cer_output": cer(predictions, references),
        "error_reduction": error_reduction(sources, predictions, references),
        "wer_output": wer(predictions, references),
        "chrf++": chrf(predictions, references),
    }
    out.update(word_prf(sources, predictions, references))
    # how often a correct (already clean) input was wrongly changed
    clean = [(s, p) for s, p, r in zip(sources, predictions, references) if s == r]
    out["false_alarm_rate"] = (sum(s != p for s, p in clean) / len(clean)) if clean else float("nan")
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def evaluate_by_type(rows: list[dict], predictions: list[str]) -> dict:
    """rows: pairs with 'src','tgt','ops'. Returns metrics per error type."""
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        for op in (r.get("ops") or ["clean"]):
            groups.setdefault(op, []).append(i)
    res = {}
    for op, idx in sorted(groups.items()):
        res[op] = {
            "n": len(idx),
            "exact_match": round(exact_match([predictions[i] for i in idx], [rows[i]["tgt"] for i in idx]), 4),
            "error_reduction": round(error_reduction([rows[i]["src"] for i in idx],
                                                     [predictions[i] for i in idx],
                                                     [rows[i]["tgt"] for i in idx]), 4),
        }
    return res
