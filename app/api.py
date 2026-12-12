"""Amharic GEC web service: FastAPI backend + Gradio UI on one server.

    uvicorn app.api:app --host 0.0.0.0 --port 7860

Endpoints
    GET  /                 Gradio interface
    POST /api/correct      {"text": "..."} -> corrected text + list of edits
    GET  /api/health       model status

Environment
    MODEL_ID    Hugging Face repo id or local folder of the fine-tuned model
                (default: models/amharic-gec-mt5/final)
    NUM_BEAMS   beam size for generation (default 4)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from amgec.diff import highlight_spans, word_edits  # noqa: E402

_LOCAL = ROOT / "models/amharic-gec-mt5/final"
MODEL_ID = os.environ.get("MODEL_ID") or (str(_LOCAL) if _LOCAL.exists()
                                          else "mahammedismail160/amharic-gec-mt5-small")
NUM_BEAMS = int(os.environ.get("NUM_BEAMS", "4"))
MAX_CHARS = 2000

_corrector = None
_lock = Lock()


def get_corrector():
    """Load the model once, on first use (keeps startup fast and tests light)."""
    global _corrector
    with _lock:
        if _corrector is None:
            from amgec.model import Corrector
            _corrector = Corrector(MODEL_ID)
    return _corrector


def set_corrector(c) -> None:
    """Inject a corrector (used by tests)."""
    global _corrector
    _corrector = c


def run_correction(text: str) -> dict:
    text = (text or "").strip()
    if not text:
        return {"input": "", "corrected": "", "edits": [], "ms": 0}
    if len(text) > MAX_CHARS:
        raise ValueError(f"Text too long ({len(text)} chars, max {MAX_CHARS}).")
    t0 = time.time()
    corrected = get_corrector().correct(text, num_beams=NUM_BEAMS)
    return {"input": text, "corrected": corrected,
            "edits": [e.to_dict() for e in word_edits(text, corrected)],
            "ms": round((time.time() - t0) * 1000)}


# ------------------------------------------------------------------ FastAPI
class CorrectRequest(BaseModel):
    text: str = Field(..., examples=["ሀኪሞች ስለ በሽታው መከላከያ ምክር ሰጡ::"])


app = FastAPI(title="Amharic Grammar & Spelling Correction API",
              description="NLP Group 09: fine-tuned mT5-small", version="1.0")


@app.get("/api/health")
def health():
    return {"status": "ok", "model": MODEL_ID, "loaded": _corrector is not None}


@app.post("/api/correct")
def correct(req: CorrectRequest):
    try:
        return run_correction(req.text)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ------------------------------------------------------------------- Gradio
EXAMPLES = [
    "ሀኪሞች ስለ በሽታው መከላከያ ምክር ሰጡ::",
    "ዛሬ ምን እንደተፈፀመብኝአውቃለሁ።",
    "ተማሪዎች እና መምህራን በጉዳዩ ላይ አስተያየተቸውን ሰጥተዋል።",
    "መካከለኛ አ ውሮፓ በአውሮፓ መካከል የሚገኝ አውራጃ ነው።",
    "የኢትዮጵያ መንግስት አዲስ የትምህርት ፖሊሲ ይፋ አደረገ።",
]

COLORS = {"homophone": "#f9c74f", "vowel": "#90be6d", "typo": "#f94144",
          "spacing (split/merge)": "#577590", "punctuation": "#43aa8b",
          "word form": "#f8961e", "inserted word": "#4d908e", "removed word": "#adb5bd"}


def ui_correct(text: str):
    try:
        r = run_correction(text)
    except ValueError as e:
        raise gr.Error(str(e))
    if not r["corrected"]:
        return [], "", [], ""
    spans = highlight_spans(r["input"], r["corrected"])
    table = [[e["label"], e["before"], e["after"]] for e in r["edits"]]
    n = len(r["edits"])
    status = (f"✅ No errors found ({r['ms']} ms)" if n == 0
              else f"✏️ {n} correction{'s' if n > 1 else ''} ({r['ms']} ms)")
    return spans, r["corrected"], table, status


with gr.Blocks(title="Amharic Spell & Grammar Checker") as demo:
    gr.Markdown("# ✍️ የአማርኛ ፊደል እና ሰዋስው አራሚ · Amharic Spell & Grammar Checker\n"
                "Fine-tuned **mT5-small** on 900k noisy→clean Amharic sentence pairs. "
                "Fixes homophones (ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ, ጸ/ፀ), vowel slips, typos, "
                "split/merged words and punctuation. *NLP Group 09*")
    with gr.Row():
        with gr.Column():
            inp = gr.Textbox(label="Amharic text", lines=6, placeholder="ጽሑፍዎን እዚህ ያስገቡ…")
            with gr.Row():
                btn = gr.Button("Correct · አርም", variant="primary")
                gr.ClearButton([inp])
            gr.Examples(EXAMPLES, inputs=inp)
        with gr.Column():
            status = gr.Markdown()
            hl = gr.HighlightedText(label="Corrections", color_map=COLORS, combine_adjacent=False)
            out = gr.Textbox(label="Corrected text", lines=4)
            edits = gr.Dataframe(headers=["type", "before", "after"], label="Changes",
                                 interactive=False, wrap=True)
    btn.click(ui_correct, inp, [hl, out, edits, status])
    inp.submit(ui_correct, inp, [hl, out, edits, status])

app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
