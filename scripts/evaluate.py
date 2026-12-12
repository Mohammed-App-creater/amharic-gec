"""Phase 4: full evaluation of the mT5 model vs. the SymSpell baseline.

Usage (Kaggle GPU or laptop):
    python scripts/evaluate.py --model-dir /path/to/final
    python scripts/evaluate.py --model-dir final --limit 500        # quicker
    python scripts/evaluate.py --skip-model                          # baseline only (CPU)

Inputs:
    data/pairs/test.jsonl       synthetic held-out test set (from make_pairs.py)
    data/pairs/train.jsonl      clean targets used to build the baseline dictionary
    data/real_test.tsv          OPTIONAL hand-corrected real typos: noisy<TAB>correct

Outputs (--out-dir, default results/):
    summary.md                  comparison tables + error analysis (paste into the report)
    metrics.json                all numbers
    by_error_type.png           chart: model vs baseline per error type
    predictions_<system>.jsonl  every prediction, for inspection
    error_analysis.jsonl        model mistakes with category labels
"""
from __future__ import annotations

import sys
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amgec.diff import word_edits  # noqa: E402
from amgec.metrics import evaluate, evaluate_by_type  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def read_real(path: Path) -> list[dict]:
    rows = []
    for line in path.open(encoding="utf-8"):
        if line.startswith("#"):
            continue
        if "\t" in line:
            src, tgt = line.rstrip("\n").split("\t", 1)
            if src.strip() and tgt.strip():
                rows.append({"src": src.strip(), "tgt": tgt.strip(), "ops": ["real"]})
    return rows


def outcome(src: str, pred: str, tgt: str) -> str:
    if src == tgt:
        return "kept correct" if pred == src else "false alarm"
    if pred == tgt:
        return "fixed"
    if pred == src:
        return "missed"
    return "wrong fix"


def run_system(name, fn, rows, out_dir):
    t0 = time.time()
    preds = fn([r["src"] for r in rows])
    secs = time.time() - t0
    with (out_dir / f"predictions_{name}.jsonl").open("w", encoding="utf-8") as f:
        for r, p in zip(rows, preds):
            f.write(json.dumps({**r, "pred": p, "outcome": outcome(r["src"], p, r["tgt"])},
                               ensure_ascii=False) + "\n")
    res = {"overall": evaluate([r["src"] for r in rows], preds, [r["tgt"] for r in rows]),
           "by_error_type": evaluate_by_type(rows, preds),
           "outcomes": dict(Counter(outcome(r["src"], p, r["tgt"]) for r, p in zip(rows, preds))),
           "seconds": round(secs, 1),
           "ms_per_sentence": round(1000 * secs / max(1, len(rows)), 1)}
    print(f"[{name}] {len(rows)} sentences in {secs:.0f}s  "
          f"exact={res['overall']['exact_match']:.3f}  err_red={res['overall']['error_reduction']:.3f}")
    return preds, res


def error_analysis(rows, preds, out_dir, n_examples=8):
    """Classify every model mistake and collect examples per category."""
    cats: Counter = Counter()
    labels_missed: Counter = Counter()
    labels_wrong: Counter = Counter()
    examples: dict[str, list] = {}
    with (out_dir / "error_analysis.jsonl").open("w", encoding="utf-8") as f:
        for r, p in zip(rows, preds):
            oc = outcome(r["src"], p, r["tgt"])
            if oc in ("fixed", "kept correct"):
                continue
            cats[oc] += 1
            gold = {(e.before, e.after) for e in word_edits(r["src"], r["tgt"])}
            made = {(e.before, e.after) for e in word_edits(r["src"], p)}
            for e in word_edits(r["src"], r["tgt"]):
                if (e.before, e.after) not in made:
                    labels_missed[e.label] += 1
            for e in word_edits(r["src"], p):
                if (e.before, e.after) not in gold:
                    labels_wrong[e.label] += 1
            rec = {"outcome": oc, "src": r["src"], "pred": p, "tgt": r["tgt"], "ops": r.get("ops")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            examples.setdefault(oc, [])
            if len(examples[oc]) < n_examples:
                examples[oc].append(rec)
    return {"outcomes": dict(cats), "missed_edit_types": dict(labels_missed.most_common()),
            "wrong_edit_types": dict(labels_wrong.most_common()), "examples": examples}


def plot_by_type(results: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    systems = list(results)
    types = sorted({t for s in systems for t in results[s]["by_error_type"]} - {"clean"})
    width = 0.8 / len(systems)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for k, s in enumerate(systems):
        vals = [results[s]["by_error_type"].get(t, {}).get("error_reduction", 0) * 100 for t in types]
        ax.bar([i + k * width for i in range(len(types))], vals, width, label=s)
    ax.set_xticks([i + width * (len(systems) - 1) / 2 for i in range(len(types))])
    ax.set_xticklabels(types, rotation=30, ha="right")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("errors removed (%)")
    ax.set_title("Error reduction by error type (higher is better)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fmt(v):
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def write_summary(out_dir, results, analysis, real_results):
    keys = ["exact_match", "error_reduction", "cer_input", "cer_output", "wer_output",
            "chrf++", "precision", "recall", "f0.5", "false_alarm_rate"]
    systems = list(results)
    L = ["# Phase 4: Evaluation results\n",
         "## Synthetic test set\n",
         "| metric | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
    for k in keys:
        L.append(f"| {k} | " + " | ".join(fmt(results[s]["overall"][k]) for s in systems) + " |")
    L.append("| ms / sentence | " + " | ".join(str(results[s]["ms_per_sentence"]) for s in systems) + " |")
    L += ["", "**error_reduction**: share of the input's character errors removed "
          "(1.0 = all fixed, 0 = no change, negative = made it worse). "
          "**f0.5**: word-level edit F-score weighting precision 2x (standard for GEC). "
          "**false_alarm_rate**: share of already-correct sentences that were changed.\n",
          "## Error reduction by error type\n",
          "| error type | n | " + " | ".join(systems) + " |", "|---|---|" + "---|" * len(systems)]
    for t in sorted(results[systems[0]]["by_error_type"]):
        n = results[systems[0]]["by_error_type"][t]["n"]
        L.append(f"| {t} | {n} | " + " | ".join(
            fmt(results[s]["by_error_type"][t]["error_reduction"]) for s in systems) + " |")
    L += ["", "![by type](by_error_type.png)\n"]
    if real_results:
        L += ["## Real typos (hand-corrected)\n",
              "| metric | " + " | ".join(real_results) + " |", "|---|" + "---|" * len(real_results)]
        for k in keys:
            L.append(f"| {k} | " + " | ".join(fmt(real_results[s]["overall"][k]) for s in real_results) + " |")
        L.append("")
    if analysis:
        L += ["## Error analysis (mT5)\n", "### Outcomes\n"]
        L += [f"- **{k}**: {v}" for k, v in analysis["outcomes"].items()]
        L += ["", "### Corrections the model missed, by type\n"]
        L += [f"- {k}: {v}" for k, v in analysis["missed_edit_types"].items()]
        L += ["", "### Wrong changes the model made, by type\n"]
        L += [f"- {k}: {v}" for k, v in analysis["wrong_edit_types"].items()]
        for oc, exs in analysis["examples"].items():
            L += ["", f"### Examples: {oc}\n", "| input | model output | correct |", "|---|---|---|"]
            L += [f"| {e['src']} | {e['pred']} | {e['tgt']} |" for e in exs]
    (out_dir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir")
    ap.add_argument("--pairs-dir", type=Path, default=Path("data/pairs"))
    ap.add_argument("--real", type=Path, default=Path("data/real_test.tsv"))
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--limit", type=int, help="evaluate only N test sentences")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--model-name", default="mT5-small (ours)")
    ap.add_argument("--extra-model", action="append", default=[],
                    help="another model to compare, NAME=PATH (repeatable)")
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--skip-baseline", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(args.pairs_dir / "test.jsonl")
    if args.limit and len(rows) > args.limit:
        rows = random.Random(0).sample(rows, args.limit)
    real = read_real(args.real) if args.real.exists() else []
    print(f"synthetic test: {len(rows)} sentences   real test: {len(real)} sentences")

    systems = {}
    if not args.skip_baseline:
        from amgec.baseline import SymSpellCorrector
        t0 = time.time()
        test_tgts = {r["tgt"] for r in rows}
        train_tgts = {r["tgt"] for r in read_jsonl(args.pairs_dir / "train.jsonl")} - test_tgts
        base = SymSpellCorrector().fit(train_tgts)
        print(f"[baseline] dictionary: {sum(base.known(w) for w in base.vocab):,} words "
              f"from {len(train_tgts):,} sentences ({time.time() - t0:.0f}s)")
        systems["SymSpell baseline"] = base.correct_sentences
    if not args.skip_model:
        from amgec.model import Corrector
        def _mk(path):
            c = Corrector(path)
            return lambda xs: c.correct_sentences(xs, batch_size=args.batch_size, num_beams=args.beams)
        systems[args.model_name] = _mk(args.model_dir)
        for spec in args.extra_model:
            nm, path = spec.split("=", 1)
            systems[nm] = _mk(path)
    systems["no correction (copy input)"] = lambda xs: list(xs)

    results, real_results, analysis = {}, {}, None
    for name, fn in systems.items():
        slug = {"SymSpell baseline": "symspell", "mT5-small (ours)": "mt5",
                "no correction (copy input)": "copy"}.get(
                    name, "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_"))
        preds, results[name] = run_system(slug, fn, rows, args.out_dir)
        if name == args.model_name:
            analysis = error_analysis(rows, preds, args.out_dir)
        if real:
            _, real_results[name] = run_system(slug + "_real", fn, real, args.out_dir)

    plot_by_type({k: v for k, v in results.items() if not k.startswith("no correction")},
                 args.out_dir / "by_error_type.png")
    (args.out_dir / "metrics.json").write_text(json.dumps(
        {"synthetic": results, "real": real_results,
         "analysis": {k: v for k, v in (analysis or {}).items() if k != "examples"}},
        ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary(args.out_dir, results, analysis, real_results)
    print(f"\nWrote {args.out_dir / 'summary.md'}")
    print((args.out_dir / "summary.md").read_text(encoding="utf-8")[:3000])


if __name__ == "__main__":
    main()
