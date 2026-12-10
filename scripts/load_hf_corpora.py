"""Download Amharic text from Hugging Face datasets into data/raw/*.jsonl.

Usage:
    python scripts/load_hf_corpora.py                 # all sources
    python scripts/load_hf_corpora.py --only wiki     # one source
    python scripts/load_hf_corpora.py --limit 50000   # cap docs per source

Each source is tried independently; if one fails (renamed dataset, needs
login, etc.) the script prints why and moves on. Add sources to SOURCES.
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
from pathlib import Path

# Script-based datasets can't be loaded by datasets>=4. Hugging Face keeps an
# auto-converted Parquet copy on the "refs/convert/parquet" branch; we read
# those files directly.
PARQUET_FALLBACK = {
    "xlsum": "hf://datasets/csebuetnlp/xlsum@refs%2Fconvert%2Fparquet/amharic/*/*.parquet",
}

SOURCES = {
    # name: (dataset id, config, split, text field(s))
    "wiki": ("wikimedia/wikipedia", "20231101.am", "train", ["text"]),
    "masakhanews": ("masakhane/masakhanews", "amh", None, ["headline", "text"]),
    "xlsum": ("csebuetnlp/xlsum", "amharic", None, ["title", "summary", "text"]),  # BBC Amharic
    # add more here, e.g. an Amharic news corpus you find on the Hub
}


def dump(name: str, limit: int | None, out_dir: Path) -> None:
    from datasets import load_dataset, DatasetDict

    ds_id, config, split, fields = SOURCES[name]
    print(f"[{name}] loading {ds_id} ({config}) ...")
    if name in PARQUET_FALLBACK:
        ds = load_dataset("parquet", data_files=PARQUET_FALLBACK[name])
    else:
        ds = load_dataset(ds_id, config) if split is None else load_dataset(ds_id, config, split=split)
    splits = list(ds.values()) if isinstance(ds, DatasetDict) else [ds]

    out_path = out_dir / f"hf_{name}.jsonl"
    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for part in splits:
            for row in part:
                text = "\n".join(str(row[k]) for k in fields if row.get(k))
                if text.strip():
                    f.write(json.dumps({"source": name, "text": text}, ensure_ascii=False) + "\n")
                    n += 1
                    if limit and n >= limit:
                        break
            if limit and n >= limit:
                break
    print(f"[{name}] wrote {n} docs -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=SOURCES)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ([args.only] if args.only else SOURCES):
        if not args.only and any(args.out_dir.glob(f"hf_{name}.jsonl")):
            print(f"[{name}] already downloaded, skipping (use --only {name} to redo)")
            continue
        try:
            dump(name, args.limit, args.out_dir)
        except Exception as e:  # keep going with the other sources
            print(f"[{name}] FAILED: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
