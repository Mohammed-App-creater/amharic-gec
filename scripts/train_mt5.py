"""Fine-tune mT5 to correct noisy Amharic (noisy -> clean).

Usage (Kaggle GPU):
    python scripts/train_mt5.py --model google/mt5-small --max-steps 15000

Resume after a disconnect (picks the latest checkpoint in --output-dir):
    python scripts/train_mt5.py --resume

Outputs (in --output-dir, default models/amharic-gec-mt5):
    checkpoint-*/           intermediate checkpoints (latest 2 kept)
    final/                  the finished model + tokenizer (use this one)
    runs/                   TensorBoard logs (loss curves for the demo)
    trainer_state.json      full training history
    test_metrics.json       quick evaluation on the test pairs
"""
from __future__ import annotations

import sys
for _s in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252, which can't print Fidel
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

import argparse
import inspect
import json
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def read_jsonl(path: Path, limit: int | None = None, seed: int = 0) -> list[dict]:
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    if limit and len(rows) > limit:
        random.Random(seed).shuffle(rows)
        rows = rows[:limit]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/mt5-small")
    ap.add_argument("--pairs-dir", type=Path, default=Path("data/pairs"))
    ap.add_argument("--output-dir", type=Path, default=Path("models/amharic-gec-mt5"))
    ap.add_argument("--max-steps", type=int, default=15000)
    ap.add_argument("--batch-size", type=int, default=16, help="per GPU")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--max-train", type=int, default=None, help="use only N training pairs")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="stop training cleanly after this many hours (Kaggle sessions die at 12 h)")
    ap.add_argument("--eval-samples", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--test-samples", type=int, default=500, help="for the quick final test")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report-to", default="tensorboard", help="tensorboard, wandb or none")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)

    set_seed(args.seed)
    print(f"GPUs: {torch.cuda.device_count()}  "
          f"({', '.join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())) or 'CPU only'})")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)

    train_rows = read_jsonl(args.pairs_dir / "train.jsonl", args.max_train, args.seed)
    val_rows = read_jsonl(args.pairs_dir / "val.jsonl", args.eval_samples, args.seed)
    print(f"train pairs: {len(train_rows):,}   val pairs: {len(val_rows):,}")

    def encode(batch):
        return tok(batch["src"], text_target=batch["tgt"],
                   max_length=args.max_length, truncation=True)

    cols = ["src", "tgt"]
    train_ds = Dataset.from_list([{c: r[c] for c in cols} for r in train_rows]).map(
        encode, batched=True, remove_columns=cols, desc="tokenizing train")
    val_ds = Dataset.from_list([{c: r[c] for c in cols} for r in val_rows]).map(
        encode, batched=True, remove_columns=cols, desc="tokenizing val")
    # A pair cut off at max_length teaches the model to stop mid-sentence: drop those instead.
    n0 = len(train_ds)
    train_ds = train_ds.filter(
        lambda b: [len(a) < args.max_length and len(t) < args.max_length
                   for a, t in zip(b["input_ids"], b["labels"])],
        batched=True, desc="dropping over-long pairs")
    print(f"dropped {n0 - len(train_ds):,} training pairs longer than {args.max_length} tokens "
          f"({100 * (n0 - len(train_ds)) / max(1, n0):.2f}%)")

    # mT5 is unstable in fp16 (NaN loss) -> fp32, or bf16 on GPUs that support it (A100/H100/L4)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    targs = dict(
        output_dir=str(args.output_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        optim="adafactor",
        lr_scheduler_type="linear",
        warmup_steps=min(500, args.max_steps // 10),
        weight_decay=0.0,
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=args.eval_every,
        save_strategy="steps",
        save_steps=args.eval_every,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        bf16=use_bf16,
        fp16=False,
        predict_with_generate=False,
        report_to=[] if args.report_to == "none" else [args.report_to],
        logging_dir=str(args.output_dir / "runs"),
        dataloader_num_workers=2,
        seed=args.seed,
    )
    # keep working across transformers versions (logging_dir was removed in newer ones)
    accepted = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    targs = {k: v for k, v in targs.items() if k in accepted}
    training_args = Seq2SeqTrainingArguments(**targs)

    trainer_kw = dict(model=model, args=training_args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorForSeq2Seq(tok, model=model))
    if "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters:
        trainer_kw["processing_class"] = tok
    else:
        trainer_kw["tokenizer"] = tok
    if args.max_hours:
        import time
        from transformers import TrainerCallback

        class TimeBudget(TrainerCallback):
            def on_train_begin(self, *a, **k):
                self.t0 = time.time()

            def on_step_end(self, a, state, control, **k):
                if time.time() - self.t0 > args.max_hours * 3600:
                    print(f"\ntime budget of {args.max_hours} h reached at step {state.global_step}: stopping")
                    control.should_training_stop = True

        trainer_kw["callbacks"] = [TimeBudget()]
    trainer = Seq2SeqTrainer(**trainer_kw)

    has_ckpt = args.resume and any(args.output_dir.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if has_ckpt else None)

    final = args.output_dir / "final"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    trainer.state.save_to_json(str(args.output_dir / "trainer_state.json"))
    print(f"saved model -> {final}")

    # ---------------- quick test on held-out pairs ----------------
    from amgec.metrics import evaluate, evaluate_by_type
    from amgec.model import Corrector

    test_rows = read_jsonl(args.pairs_dir / "test.jsonl", args.test_samples, args.seed)
    corr = Corrector(str(final), max_length=args.max_length)
    preds = corr.correct_sentences([r["src"] for r in test_rows], batch_size=32, num_beams=4)
    metrics = {"overall": evaluate([r["src"] for r in test_rows], preds, [r["tgt"] for r in test_rows]),
               "by_error_type": evaluate_by_type(test_rows, preds)}
    (args.output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (args.output_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r, p in zip(test_rows, preds):
            f.write(json.dumps({**r, "pred": p}, ensure_ascii=False) + "\n")
    print(json.dumps(metrics["overall"], indent=2))


if __name__ == "__main__":
    main()
