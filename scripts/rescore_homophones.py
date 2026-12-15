"""Where do the remaining mistakes come from?

Reads a predictions_*.jsonl written by evaluate.py and reports
  * strict exact match
  * exact match if homophone letters (ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ, ጸ/ፀ) are treated as the same letter
  * exact match by number of injected errors and by error type

    python scripts/rescore_homophones.py results/predictions_mt5.jsonl [more.jsonl ...]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amgec.fidel import collapse_homophones as H  # noqa: E402


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "   n/a"


def report(path: Path) -> dict:
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    n = len(rows)
    strict = sum(r["pred"] == r["tgt"] for r in rows)
    loose = sum(H(r["pred"]) == H(r["tgt"]) for r in rows)
    wrong = [r for r in rows if r["pred"] != r["tgt"]]
    only_h = sum(H(r["pred"]) == H(r["tgt"]) for r in wrong)
    untouched = sum(r["pred"] == r["src"] for r in wrong)
    clean = [r for r in rows if not r.get("ops")]
    fa = [r for r in clean if r["pred"] != r["tgt"]]
    fa_h = sum(H(r["pred"]) == H(r["tgt"]) for r in fa)

    print(f"\n=== {path.name}  ({n} sentences) ===")
    print(f"fully correct, strict:               {strict:4d}  {pct(strict, n)}")
    print(f"fully correct, homophones ignored:   {loose:4d}  {pct(loose, n)}")
    print(f"wrong sentences:                     {len(wrong):4d}")
    print(f"  wrong ONLY in homophone spelling:  {only_h:4d}  {pct(only_h, len(wrong))} of wrong")
    print(f"  model left the input unchanged:    {untouched:4d}  {pct(untouched, len(wrong))} of wrong")
    print(f"clean inputs changed (false alarms): {len(fa):4d} of {len(clean)}; "
          f"{fa_h} of them differ only in homophone spelling")

    by_n = defaultdict(lambda: [0, 0, 0])
    by_t = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        ok, okh = r["pred"] == r["tgt"], H(r["pred"]) == H(r["tgt"])
        ops = r.get("ops") or []
        for key, table in [(len(ops), by_n)] + [(t, by_t) for t in set(ops)]:
            table[key][0] += 1
            table[key][1] += ok
            table[key][2] += okh
    print("\nerrors in sentence     n   strict   homophones ignored")
    for k in sorted(by_n):
        a = by_n[k]
        print(f"{k:>18d} {a[0]:5d}  {pct(a[1], a[0])}   {pct(a[2], a[0])}")
    print("\nsentences containing   n   strict   homophones ignored")
    for k in sorted(by_t):
        a = by_t[k]
        print(f"{k:>18s} {a[0]:5d}  {pct(a[1], a[0])}   {pct(a[2], a[0])}")
    return {"n": n, "strict": strict / n, "homophones_ignored": loose / n}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(Path(p))
