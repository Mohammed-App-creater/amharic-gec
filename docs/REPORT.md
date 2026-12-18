# Amharic Grammar Error Correction & Fidel Spell Checker

**NLP Group 09 · Project report · December 2026**

Code: [github.com/Mohammed-App-creater/amharic-gec](https://github.com/Mohammed-App-creater/amharic-gec) · Model: [mahammedismail160/amharic-gec-mt5-small](https://huggingface.co/mahammedismail160/amharic-gec-mt5-small)

## 1. Summary

We built a system that takes an Amharic sentence with spelling or grammar mistakes and returns the corrected sentence. No labelled Amharic correction data exists, so we collected 455,036 clean sentences, damaged them with our own noise generator, and fine-tuned mT5-small to undo the damage.

On 2,000 held-out test sentences the final model returns a fully correct sentence 56.6% of the time, against 14.7% if nothing is corrected and 20.5% for a dictionary baseline (SymSpell). It removes 61% of the character errors and wrongly changes 8.5% of sentences that were already correct.

## 2. Data

| Source | Clean sentences |
|---|---|
| XL-Sum (Amharic) | 124,444 |
| Amharic Wikipedia | 103,947 |
| BBC Amharic (scraped) | 91,737 |
| DW Amharic (scraped) | 69,281 |
| MasakhaNEWS | 44,948 |
| VOA Amharic (scraped) | 9,060 |
| Fana (scraped) | 8,938 |
| ENA (scraped) | 2,681 |
| **Total** | **455,036** |

**Cleaning** (`src/amgec/normalize.py`): Unicode NFC, removal of HTML, URLs, mentions and Latin words, `::` and `፡፡` rewritten as `።`, runs of three or more repeated letters collapsed. A sentence is kept if it has 3–60 words, is at least 85% Ethiopic script, and is not a duplicate. Raw and clean examples are in notebook 01.

**Homophone letters.** Amharic has letter groups that sound the same (ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ, ጸ/ፀ). We keep the original spelling in the training targets and collapse homophones only for dictionary lookups.

## 3. Synthetic errors

The noise generator (`src/amgec/noise.py`) applies ten error types to clean sentences:

| Type | What it does |
|---|---|
| homophone | swaps a letter for one that sounds the same |
| vowel | changes the vowel order of a letter (ለ → ሉ) |
| keyboard | replaces a letter with a neighbouring key |
| delete / duplicate / transpose | removes, doubles or swaps letters |
| split / merge | inserts or removes a space |
| punct | damages punctuation |
| morph | swaps a suffix (gender, number, definiteness) |

About 12% of words receive an error, with at most four errors per sentence, and 15% of sentences are left clean so the model learns not to change correct text. The corpus is split into train, validation and test **before** noise is added (seed 42), so no test sentence appears in training in any form. This gives 902,072 training pairs (two noisy copies per sentence), 2,000 validation pairs and 2,000 test pairs.

## 4. Tokenizer

We trained a 16,000-token BPE tokenizer seeded with every Fidel letter and compared it with mT5's SentencePiece tokenizer on the same sentences.

| Tokenizer | Tokens per word | Unknown tokens |
|---|---|---|
| Our Amharic BPE | 1.61 | 0 |
| mT5 SentencePiece | 3.38 | 0 |

Our tokenizer splits Amharic words into about half as many pieces. The model itself still uses the mT5 tokenizer, because the pretrained weights only work with the vocabulary they were trained on. Example splits are in notebook 02.

## 5. Model and training

We fine-tuned `google/mt5-small` (300M parameters) as a sequence-to-sequence model: noisy sentence in, clean sentence out. Training ran on Kaggle (2× T4 GPU) with Adafactor, a linear learning-rate decay, 32 sentences per update, and 32-bit floats, because mT5 produces NaN losses in fp16.

| Version | Training | Change |
|---|---|---|
| v1 | 15,000 steps, lr 5e-4 | first model; best validation loss 0.183 |
| v2 | +15,000 steps, lr 3e-4 | fresh noise, with more of the error types v1 handled worst; validation loss 0.153 |
| v3 | up to +24,000 steps, lr 3e-4 | fresh noise again; maximum length raised from 128 to 192 tokens, and over-long pairs dropped instead of cut off |

Each version was uploaded only if it beat the previous one on the same test set. Loss curves are saved as `loss_curve*.png` in the output of Kaggle notebooks 03, 05 and 06.

**A length bug we found.** Up to v2, inputs and outputs were cut at 128 tokens (about 38 words). A cut-off output counts as dozens of character errors, so a few long sentences dragged the "errors removed" score down heavily. All results below use a 256-token limit at inference. Fixing this alone moved v2 from 0.356 to 0.579 errors removed, while its exact-match score barely changed (0.532 to 0.535).

## 6. Results

Synthetic test set, 2,000 sentences, same for all systems.

| Metric | No correction | SymSpell baseline | mT5 v2 | **mT5 v3** |
|---|---|---|---|---|
| Sentences fully correct | 0.147 | 0.205 | 0.535 | **0.566** |
| Character errors removed | 0.000 | −0.599 | 0.579 | **0.613** |
| chrF++ | 90.5 | 89.1 | 95.7 | **96.1** |
| Precision (word edits) | – | 0.382 | 0.894 | **0.896** |
| Recall (word edits) | 0.000 | 0.638 | 0.680 | **0.716** |
| F0.5 | 0.000 | 0.416 | 0.841 | **0.853** |
| Correct sentences wrongly changed | 0.000 | 0.580 | 0.085 | 0.085 |

SymSpell makes the text worse overall: it finds many errors but also "corrects" 58% of sentences that were already right, because Amharic's rich word forms are missing from any fixed word list. v1 scored 0.497 sentences fully correct; its other scores were measured before the length fix and are not comparable. Inference takes about 170 ms per sentence on a T4 GPU with beam size 4.

**Character errors removed, by error type**

| Error type | v2 | v3 |
|---|---|---|
| punct | 0.715 | 0.736 |
| split | 0.721 | 0.719 |
| merge | 0.671 | 0.698 |
| homophone | 0.637 | 0.657 |
| duplicate | 0.607 | 0.656 |
| transpose | 0.560 | 0.620 |
| vowel | 0.541 | 0.575 |
| morph | 0.551 | 0.574 |
| keyboard | 0.513 | 0.548 |
| delete | 0.379 | 0.439 |

**Real typos.** Our hand-corrected set currently holds one sentence, a typo found in a BBC article (ውድቅ አድገዋል → ውድቅ አድርገዋል). v2 and v3 fix it; v1 and SymSpell do not. One sentence is not evidence, so performance on real typing errors is still unmeasured.

## 7. Error analysis

**Errors compound.** The model fixes a single error about two times in three, and a sentence only counts as correct if every error in it is fixed. The measured scores match what multiplying 0.67 predicts:

| Errors in sentence | Sentences | Fully correct | 0.67 to that power |
|---|---|---|---|
| 0 | 295 | 91.5% | – |
| 1 | 847 | 67.2% | 67% |
| 2 | 371 | 46.1% | 45% |
| 3 | 236 | 30.1% | 30% |
| 4 | 251 | 20.3% | 20% |

So the model is not confused by several errors together; it simply has to succeed several times. Our test is harsh in this respect: 43% of its sentences contain two or more errors.

**Other findings** (`scripts/rescore_homophones.py`, notebook 07):

- **Homophones are not the main problem.** If homophone spelling is ignored, the score rises only from 56.6% to 61.4%.
- **Deleted letters are hardest.** Only 19.5% of sentences containing a deleted letter come out fully correct. A deleted letter often leaves another valid word, so nothing looks wrong.
- **The model is cautious.** In 28% of the sentences it got wrong, it changed nothing at all.

## 8. Web application

`app/api.py` is a FastAPI server with a `POST /api/correct` endpoint and a Gradio interface on the same port. The interface highlights each change and labels its type (homophone, vowel, typo, spacing, punctuation, word form).

```bash
pip install -r requirements.txt
python -m app.api          # then open http://localhost:7860
```

The first start downloads the model from Hugging Face. We planned to host the app on Hugging Face Spaces, but Spaces now requires a paid plan for this kind of app, so the demo runs locally.

## 9. Limitations and future work

- **Synthetic errors only.** The model has learned our noise generator's mistakes. The most useful next step is a test set of 50–100 real typos with corrections (`data/real_test.tsv`).
- **Per-error accuracy.** Reaching 80% fully correct sentences on this test would need the single-error fix rate to rise from 67% to roughly 88%. More training of mT5-small added about 3 points per run, so a larger model (mT5-base) is the next thing to try.
- **Metrics.** We report chrF++ and edit-level precision, recall and F0.5. BLEU and ROUGE were not computed.
- **Consistent spelling.** The news text itself spells some words with different homophone letters, which limits how well any model can score on them.

## 10. Reproducing the work

| Notebook | Stage |
|---|---|
| `01_data_collection_and_cleaning` | scraping, cleaning, raw vs clean text |
| `02_noise_pairs_and_tokenizer` | error generation, tokenizer training and comparison |
| `03_train_mt5_kaggle` | v1 training and loss curve |
| `04_evaluate_and_deploy_kaggle` | evaluation against SymSpell, model upload |
| `05_improve_v2_kaggle`, `06_improve_v3_kaggle` | v2 and v3 training and comparison |
| `07_error_sources_kaggle` | error analysis |

`python -m pytest -q` runs the 26 unit tests for cleaning, noise, metrics, the baseline and the app.
