"""Turn the clean corpus into (noisy -> clean) training pairs.

Usage:
    python scripts/make_pairs.py --copies 2 --seed 42
Outputs (JSONL, one pair per line: {"src", "tgt", "ops"}):
    data/pairs/train.jsonl
    data/pairs/val.jsonl
    data/pairs/test.jsonl
    data/pairs/summary.json   counts of each error type per split

The split is done on CLEAN sentences before noising, so no test sentence
(in any noisy form) ever appears in training.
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
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amgec.noise import NoiseConfig, NoiseGenerator  # noqa: E402


def write_split(name, sents, copies, gen, out_dir):
    counts = Counter()
    n = 0
    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for s in sents:
            for _ in range(copies):
                src, ops = gen(s)
                counts.update(ops or ["clean"])
                f.write(json.dumps({"src": src, "tgt": s, "ops": ops}, ensure_ascii=False) + "\n")
                n += 1
    return n, dict(counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=Path("data/clean/corpus.txt"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/pairs"))
    ap.add_argument("--val", type=int, default=2000, help="clean sentences for val")
    ap.add_argument("--test", type=int, default=2000, help="clean sentences for test")
    ap.add_argument("--copies", type=int, default=2, help="noisy versions per train sentence")
    ap.add_argument("--error-rate", type=float, default=0.12)
    ap.add_argument("--clean-prob", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42, help="fixes the train/val/test split")
    ap.add_argument("--noise-seed", type=int, default=None,
                    help="different seed for TRAIN noise only (val/test stay identical)")
    ap.add_argument("--weights", default=None,
                    help="override error-type weights, e.g. 'keyboard=0.16,delete=0.12'")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sents = [l.strip() for l in args.corpus.open(encoding="utf-8") if l.strip()]
    random.Random(args.seed).shuffle(sents)
    test, val, train = (sents[:args.test],
                        sents[args.test:args.test + args.val],
                        sents[args.test + args.val:])

    cfg = NoiseConfig(error_rate=args.error_rate, clean_prob=args.clean_prob)
    train_cfg = NoiseConfig(error_rate=args.error_rate, clean_prob=args.clean_prob)
    if args.weights:  # only the TRAIN noise mix changes; val/test stay comparable across runs
        for kv in args.weights.split(","):
            k, v = kv.split("=")
            train_cfg.weights[k.strip()] = float(v)
        print("train noise weights:", train_cfg.weights)
    summary = {}
    for i, (name, part, copies) in enumerate(
            [("train", train, args.copies), ("val", val, 1), ("test", test, 1)]):
        seed = args.noise_seed if (name == "train" and args.noise_seed is not None) else args.seed + i
        gen = NoiseGenerator(train_cfg if name == "train" else cfg, seed=seed)
        n, counts = write_split(name, part, copies, gen, args.out_dir)
        summary[name] = {"pairs": n, "clean_sentences": len(part), "ops": counts}
        print(f"{name}: {n} pairs")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
