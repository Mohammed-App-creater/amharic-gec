---
title: Amharic Spell & Grammar Checker
emoji: ✍️
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Fine-tuned mT5 that corrects Amharic spelling & grammar
---

# የአማርኛ ፊደል እና ሰዋስው አራሚ · Amharic Spell & Grammar Checker

Fine-tuned **mT5-small** (NLP Group 09) that corrects Amharic text:
homophones (ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ, ጸ/ፀ), vowel slips, keyboard typos, split/merged
words, punctuation and simple suffix errors.

- **UI:** this page (Gradio)
- **API:** `POST /api/correct` with `{"text": "..."}` → corrected text + list of edits
- **Docs:** `/docs` (FastAPI Swagger UI)

Code: https://github.com/Mohammed-App-creater/amharic-gec
