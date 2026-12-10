"""Clean every data/raw/*.jsonl file into one sentence-per-line corpus.

Usage:
    python scripts/build_corpus.py
Outputs:
    data/clean/corpus.txt            clean sentences, one per line
    data/clean/stats.json            counts per source + filter reasons
    data/clean/raw_vs_clean.md       before/after examples (demo item 1)
"""
from __future__ import annotations

import sys
for _s in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252, which can't print Fidel
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amgec.normalize import SentenceFilter, clean_document  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/clean"))
    ap.add_argument("--examples", type=int, default=15)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    filt = SentenceFilter()
    per_source: dict[str, int] = {}
    examples: list[tuple[str, list[str]]] = []
    rng = random.Random(0)
    total = 0

    with (args.out_dir / "corpus.txt").open("w", encoding="utf-8") as out:
        for path in sorted(args.raw_dir.glob("*.jsonl")):
            n_src = 0
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    doc = json.loads(line)
                    sents = clean_document(doc["text"], filt)
                    for s in sents:
                        out.write(s + "\n")
                    n_src += len(sents)
                    if sents and len(examples) < args.examples and rng.random() < 0.05:
                        examples.append((doc["text"][:400], sents[:3]))
            per_source[path.stem] = n_src
            total += n_src
            print(f"{path.name}: {n_src} sentences")

    stats = {"total_sentences": total, "per_source": per_source, "filter": filt.stats}
    (args.out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    with (args.out_dir / "raw_vs_clean.md").open("w", encoding="utf-8") as f:
        f.write("# Raw vs. cleaned text\n\n")
        for i, (raw, clean) in enumerate(examples, 1):
            f.write(f"## Example {i}\n\n**Raw:**\n\n```\n{raw}\n```\n\n**Clean:**\n\n")
            f.write("\n".join(f"- {s}" for s in clean) + "\n\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
