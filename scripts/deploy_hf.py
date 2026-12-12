"""Upload the trained model to the Hugging Face Hub and deploy the web app as a Space.

Usage (needs a Hugging Face *write* token):
    HF_TOKEN=hf_xxx python scripts/deploy_hf.py --model-dir path/to/final
    HF_TOKEN=hf_xxx python scripts/deploy_hf.py --model-dir final --skip-model   # app only

Creates (public by default, so the Space can download the model):
    https://huggingface.co/<user>/amharic-gec-mt5-small          the model
    https://huggingface.co/spaces/<user>/amharic-spell-checker   the web app
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_CARD = """---
language: am
license: mit
base_model: google/mt5-small
tags: [grammatical-error-correction, spelling-correction, amharic, mt5]
---

# Amharic grammar & spelling correction (mT5-small)

Fine-tuned `google/mt5-small` that rewrites noisy Amharic sentences into corrected
ones. Trained on ~900k synthetic (noisy, clean) pairs built from ~450k clean
sentences (BBC/VOA/DW Amharic, ENA, Fana, Amharic Wikipedia, MasakhaNEWS, XL-Sum).

Error types: homophones (ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ, ጸ/ፀ), vowel-order slips, keyboard typos,
deleted/duplicated/swapped letters, split/merged words, punctuation, suffix errors.

## Results (synthetic held-out test)
{metrics}

## Usage
```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
tok = AutoTokenizer.from_pretrained("{repo}")
model = AutoModelForSeq2SeqLM.from_pretrained("{repo}")
x = tok(["ሀኪሞች ስለ በሽታው ምክር ሰጡ::"], return_tensors="pt")
print(tok.batch_decode(model.generate(**x, num_beams=4, max_new_tokens=128), skip_special_tokens=True))
```

Code: https://github.com/Mohammed-App-creater/amharic-gec (NLP Group 09)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--model-name", default="amharic-gec-mt5-small")
    ap.add_argument("--space-name", default="amharic-spell-checker")
    ap.add_argument("--metrics", type=Path, help="test_metrics.json / metrics.json for the model card")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--skip-space", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN (a Hugging Face token with WRITE access).")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    model_repo = f"{user}/{args.model_name}"
    space_repo = f"{user}/{args.space_name}"

    if not args.skip_model:
        metrics = ""
        if args.metrics and args.metrics.exists():
            m = json.loads(args.metrics.read_text())
            syn = m.get("synthetic", {})
            main_key = next((k for k in syn if k.startswith("mT5")), None)
            m = m.get("overall") or (syn[main_key].get("overall", syn[main_key]) if main_key else {})
            metrics = "\n".join(f"- **{k}**: {v}" for k, v in m.items())
        api.create_repo(model_repo, private=args.private, exist_ok=True)
        (args.model_dir / "README.md").write_text(
            MODEL_CARD.replace("{metrics}", metrics or "see repository").replace("{repo}", model_repo),
            encoding="utf-8")
        print(f"uploading model -> https://huggingface.co/{model_repo}")
        api.upload_folder(folder_path=str(args.model_dir), repo_id=model_repo,
                          commit_message="Upload fine-tuned Amharic GEC model")

    if not args.skip_space:
        try:
            api.create_repo(space_repo, repo_type="space", space_sdk="docker", exist_ok=True,
                            private=args.private)
        except Exception as e:  # HF now needs PRO for Docker/Gradio Spaces on free CPU
            print(f"Space not created: {str(e).splitlines()[0][:200]}")
            print("Model is on the Hub. Run the app locally instead:\n"
                  f"  MODEL_ID={model_repo} uvicorn app.api:app --port 7860")
            return
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for f in (ROOT / "deploy/space").iterdir():
                shutil.copy(f, tmp / f.name)
            shutil.copytree(ROOT / "app", tmp / "app", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(ROOT / "src", tmp / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
            api.upload_folder(folder_path=str(tmp), repo_id=space_repo, repo_type="space",
                              commit_message="Deploy Amharic spell checker app")
        api.add_space_variable(space_repo, "MODEL_ID", model_repo)
        if args.private:
            api.add_space_secret(space_repo, "HF_TOKEN", token)
        print(f"Space building -> https://huggingface.co/spaces/{space_repo}  (takes ~5-10 min)")


if __name__ == "__main__":
    main()
