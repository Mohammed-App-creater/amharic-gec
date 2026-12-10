"""Train a custom Amharic BPE tokenizer and compare it with mT5's tokenizer.

Usage:
    python scripts/train_tokenizer.py                      # train + compare
    python scripts/train_tokenizer.py --vocab-size 16000
    python scripts/train_tokenizer.py --skip-mt5           # offline / no transformers

Outputs:
    tokenizers/amharic-bpe/tokenizer.json   the trained BPE tokenizer
    tokenizers/comparison.json              fertility & splits (for the report)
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
from pathlib import Path

# Words with rich Amharic morphology: prefixes + root + suffixes stacked together
DEMO_WORDS = [
    "ስለማይመጡባቸው",    # because they won't come to them
    "ኢትዮጵያውያን",      # Ethiopians
    "አልተገኘችም",        # she was not found
    "በሚቀጥለው",         # in the next
    "ተማሪዎቻቸውን",      # their students (object)
    "እንዲያደርጉ",        # so that they do
    "የሚያስፈልጋቸውን",    # what they need
    "ከተሞቻችን",          # our cities
    "አስተያየታቸውን",    # their opinion (object)
    "ሐኪሞች",            # doctors (homophone ሐ)
]


def train_bpe(corpus: Path, out_dir: Path, vocab_size: int):
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.normalizer = normalizers.NFC()
    # split on whitespace and punctuation (Ethiopic punctuation included)
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    # seed with every Fidel letter + Ethiopic punctuation/digits so no Amharic
    # character can ever become <unk>, even rare ones missing from the corpus
    import unicodedata
    fidel = [chr(c) for c in range(0x1200, 0x139F)
             if unicodedata.name(chr(c), "").startswith("ETHIOPIC")]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        initial_alphabet=fidel,
        min_frequency=2,
        special_tokens=["<pad>", "<unk>", "<s>", "</s>"],
        show_progress=True,
    )
    tok.train([str(corpus)], trainer)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_dir / "tokenizer.json"))
    return tok


def fertility(encode, sentences: list[str]) -> float:
    """Average number of tokens per word (lower = more efficient)."""
    n_tok = n_word = 0
    for s in sentences:
        n_tok += len(encode(s))
        n_word += len(s.split())
    return n_tok / max(1, n_word)


def unk_rate(encode, unk: str | None, sentences: list[str]) -> float:
    if unk is None:
        return 0.0
    toks = [t for s in sentences for t in encode(s)]
    return sum(t == unk for t in toks) / max(1, len(toks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=Path("data/clean/corpus.txt"))
    ap.add_argument("--out-dir", type=Path, default=Path("tokenizers"))
    ap.add_argument("--vocab-size", type=int, default=16000)
    ap.add_argument("--sample", type=int, default=5000, help="sentences for fertility stats")
    ap.add_argument("--skip-mt5", action="store_true")
    args = ap.parse_args()

    bpe = train_bpe(args.corpus, args.out_dir / "amharic-bpe", args.vocab_size)
    print(f"BPE vocab size: {bpe.get_vocab_size()}")

    sents = [l.strip() for l in args.corpus.open(encoding="utf-8") if l.strip()]
    random.Random(0).shuffle(sents)
    sample = sents[: args.sample]

    tokenizers = {"Our BPE": (lambda s: bpe.encode(s).tokens, "<unk>")}
    if not args.skip_mt5:
        try:
            from transformers import AutoTokenizer
            mt5 = AutoTokenizer.from_pretrained("google/mt5-small")
            tokenizers["mT5 (SentencePiece)"] = (mt5.tokenize, mt5.unk_token)
        except Exception as e:
            print(f"[mT5 skipped] {type(e).__name__}: {e}")

    report = {"vocab_size": bpe.get_vocab_size(), "sample_sentences": len(sample), "tokenizers": {}}
    print(f"\n{'tokenizer':22s} {'tokens/word':>12s} {'unk rate':>10s}")
    for name, (enc, unk) in tokenizers.items():
        f, u = fertility(enc, sample), unk_rate(enc, unk, sample)
        report["tokenizers"][name] = {"fertility": round(f, 3), "unk_rate": round(u, 5),
                                      "splits": {w: enc(w) for w in DEMO_WORDS}}
        print(f"{name:22s} {f:12.2f} {u:10.4f}")

    (args.out_dir / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nSplits of morphologically complex words:")
    for w in DEMO_WORDS:
        print(f"  {w}")
        for name, (enc, _) in tokenizers.items():
            print(f"    {name:22s} {' | '.join(enc(w))}")

    print(f"\nSaved {args.out_dir / 'amharic-bpe' / 'tokenizer.json'} and comparison.json")


if __name__ == "__main__":
    main()
