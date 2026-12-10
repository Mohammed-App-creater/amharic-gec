"""Load a fine-tuned mT5 corrector and run it on text.

    from amgec.model import Corrector
    c = Corrector("models/amharic-gec-mt5")
    c.correct(["ሀኪሞች ምክር ሰጡ።"])
"""
from __future__ import annotations

import re

_SENT_END = re.compile(r"(?<=[።?!])\s+")


class Corrector:
    def __init__(self, model_dir: str, device: str | None = None, max_length: int = 128):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(self.device).eval()
        self.max_length = max_length

    def _generate(self, sentences: list[str], num_beams: int) -> list[str]:
        enc = self.tokenizer(sentences, return_tensors="pt", padding=True,
                             truncation=True, max_length=self.max_length).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_length, num_beams=num_beams)
        return [t.strip() for t in self.tokenizer.batch_decode(out, skip_special_tokens=True)]

    def correct_sentences(self, sentences: list[str], batch_size: int = 32,
                          num_beams: int = 4) -> list[str]:
        out: list[str] = []
        for i in range(0, len(sentences), batch_size):
            out.extend(self._generate(sentences[i:i + batch_size], num_beams))
        return out

    def correct(self, texts: list[str] | str, batch_size: int = 32, num_beams: int = 4):
        """Correct paragraphs: split into sentences, correct, and rejoin."""
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        pieces, owners = [], []
        for t_i, t in enumerate(texts):
            for s in _SENT_END.split(t.strip()):
                if s:
                    pieces.append(s)
                    owners.append(t_i)
        fixed = self.correct_sentences(pieces, batch_size, num_beams)
        joined = [[] for _ in texts]
        for o, f in zip(owners, fixed):
            joined[o].append(f)
        result = [" ".join(j) for j in joined]
        return result[0] if single else result
