# Amharic Grammar Error Correction & Fidel Spell Checker — NLP Group 09

Noisy Amharic in → corrected Amharic out. We build clean text from news and
Wikipedia, corrupt it with a rule-based noise generator, and fine-tune mT5 to
undo the damage.

**Full write-up: [docs/REPORT.md](docs/REPORT.md)** (also as [Word](docs/Amharic_GEC_Report.docx) and [slides](docs/Amharic_GEC_Presentation.pptx)). Final model (v3): 56.6% of test sentences fully
corrected, 61% of character errors removed, F0.5 0.85.

## Status

| Phase | What | Status |
|---|---|---|
| 1 | Scraping + HF corpora + cleaning | ✅ done: 455k clean sentences |
| 2 | Noise generator + pair building | ✅ code done and tested |
| 2 | BPE tokenizer + comparison with mT5 | ✅ done: BPE 1.61 vs mT5 3.38 tokens/word |
| 3 | mT5 fine-tuning on Kaggle (`notebooks/03_…`) | ✅ done: v1 (15k steps), then v2 and v3 (`notebooks/05_…`, `06_…`) |
| 4 | Evaluation vs SymSpell baseline + error analysis (`notebooks/04_…`) | ✅ code done, run on Kaggle |
| 5 | FastAPI + Gradio app, deploy to HF Spaces (`app/`, `deploy/`) | ✅ code done, deploy from notebook 04 |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                   # should print 26 passed
```

## Run Phase 1–2

```bash
# 1. collect raw text (each command is resumable; Ctrl+C is safe)
python scripts/scrape_news.py --site bbc --max-pages 3000
python scripts/scrape_news.py --site voa --max-pages 3000
python scripts/scrape_news.py --site fana --max-pages 3000    # local sites: fana, ena, dw
python scripts/load_hf_corpora.py                              # Wikipedia, MasakhaNEWS, XL-Sum

# 2. clean -> data/clean/corpus.txt (+ stats.json, raw_vs_clean.md for the demo)
python scripts/build_corpus.py

# 3. make noisy/clean pairs -> data/pairs/{train,val,test}.jsonl
python scripts/make_pairs.py --copies 2 --seed 42

# 4. train our BPE tokenizer and compare with mT5
python scripts/train_tokenizer.py --vocab-size 16000
```

Each site can run in its own terminal at the same time. BBC, VOA and Fana use
fixed article-URL patterns; ENA and DW use **auto mode**, which saves
any page with at least 400 characters of mostly-Amharic paragraph text.

If a scraper saves 0 articles, the site layout changed: open an article,
inspect it in the browser, and update `article_pattern` / `content_selector`
in `SITES` inside `scripts/scrape_news.py`.

## Run the web app locally

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
MODEL_ID=<hf-user>/amharic-gec-mt5-small uvicorn app.api:app --port 7860
# UI:  http://localhost:7860      API docs: http://localhost:7860/docs
curl -X POST localhost:7860/api/correct -H 'content-type: application/json' \
     -d '{"text": "ሀኪሞች ስለ በሽታው ምክር ሰጡ::"}'
```

## Project layout

```
src/amgec/
  fidel.py        Fidel tables: rows/orders, homophones, keyboard neighbours
  normalize.py    cleaning, sentence splitting, filtering, dedup
  noise.py        synthetic error generator (10 error types)
  metrics.py      exact match, CER/WER, error reduction, chrF++, word P/R/F0.5
  model.py        Corrector: load the trained model and correct text
  baseline.py     SymSpell dictionary baseline
  diff.py         word-level edits + labels for highlighting/error analysis
app/
  api.py          FastAPI (/api/correct) + Gradio UI on one server
deploy/space/     Hugging Face Space (Docker) files
scripts/
  scrape_news.py      crawler: BBC, VOA, Fana, ENA, DW Amharic
  load_hf_corpora.py  Amharic Wikipedia, MasakhaNEWS, XL-Sum from Hugging Face
  build_corpus.py     raw -> clean sentence corpus
  make_pairs.py       clean corpus -> train/val/test pairs
  train_tokenizer.py  Amharic BPE tokenizer + comparison with mT5
  train_mt5.py        fine-tune mT5 (noisy -> clean), checkpoints, quick test
  evaluate.py         full evaluation: mT5 vs SymSpell, by error type, error analysis
  deploy_hf.py        upload model to HF Hub + deploy the Space
notebooks/
  01_data_collection_and_cleaning.ipynb
  02_noise_pairs_and_tokenizer.ipynb
  03_train_mt5_kaggle.ipynb    run on Kaggle (GPU T4 x2)
  04_evaluate_and_deploy_kaggle.ipynb
tests/            unit tests + sample raw data
data/             raw/ clean/ pairs/ (not committed to git)
```

## Key design decisions

1. **Targets keep standard spelling.** Cleaning removes only real noise
   (URLs, emoji, Latin text, broken punctuation such as `::` → `።`, letter
   floods such as `በጣምምም` → `በጣም`). It does **not** merge homophones, because
   fixing homophone misuse is part of the task. `fidel.collapse_homophones()`
   (ሐ→ሀ, ሠ→ሰ, ዐ→አ, ፀ→ጸ) exists only for lookups and detection.
2. **Split before noising.** Test sentences never appear in training, in any
   noisy form.
3. **Every pair records its error types** (`"ops"`), so we can report accuracy
   per error type.
4. **15% of sentences stay clean** so the model learns to leave correct text
   alone.

## Error types in the noise generator

| Type | Example (clean → noisy) | Default weight |
|---|---|---|
| homophone | ተካሄደ → ተካሔደ, አስተያየት → ኣስተያየት | 0.25 |
| vowel | ላይ → ላየ, በ → ብ | 0.18 |
| keyboard | ሰጥተዋል → ሰፍተዋል | 0.10 |
| delete | ለህዝቡ → ለህዝ | 0.08 |
| duplicate | ምክር → ምክርር | 0.05 |
| transpose | ነዋሪዎች → ነሪዋዎች | 0.05 |
| split | ትምህርት → ትምህ ርት | 0.07 |
| merge | አስፈላጊ ነው → አስፈላጊነው | 0.07 |
| punct | ። dropped / `::` / `.`; ፣ dropped | 0.07 |
| morph | drop object -ን; -ዎች↔-ኦች, -ው↔-ዋ, -ቱ↔-ቷ | 0.08 |

Change the weights in `NoiseConfig` (or pass your own dict). `morph` is a
simple, rule-based start at grammar errors. Improving it with real
agreement errors is a good task for the group's strongest Amharic speaker.

## Notes for training (Phase 3)

- Start with `google/mt5-small`; move to `mt5-base` if the GPU allows.
- **Don't use fp16 with mT5.** It often gives NaN loss. Use fp32 with Adafactor.
- Inputs are sentence-level; cap at about 128 tokens.
