"""Torch-free prompt-injection detector: ONNX Runtime + `tokenizers` only.

This is what the API serves. It needs only the serving dependencies
(numpy, onnxruntime, tokenizers), so the Docker image has no torch.

A model directory (written by `train.py`) holds:
    model.onnx      INT8 (or FP32) sequence classifier, outputs logits
    tokenizer.json  the fine-tuned model's tokenizer
    metadata.json   threshold, head/tail token budget, special-token ids, metrics
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Character-level cut applied before tokenization (and by the classical models).
HEAD_CHARS, TAIL_CHARS = 3000, 1000


def truncate(text: str) -> str:
    """Keep the head and tail of very long prompts; injections usually sit at either end."""
    if len(text) <= HEAD_CHARS + TAIL_CHARS:
        return text
    return text[:HEAD_CHARS] + " … " + text[-TAIL_CHARS:]


def head_tail_ids(ids: list[int], max_len: int, head_tokens: int, cls_id: int, sep_id: int) -> list[int]:
    """[CLS] + first `head_tokens` + last (max_len - 2 - head_tokens) tokens + [SEP]."""
    budget = max_len - 2
    if len(ids) > budget:
        ids = ids[:head_tokens] + ids[-(budget - head_tokens):]
    return [cls_id, *ids, sep_id]


def encode_ids(tokenizer, texts, max_len: int, head_tokens: int, cls_id: int, sep_id: int) -> list[list[int]]:
    """Tokenize with a `tokenizers.Tokenizer`, exactly as the model was fine-tuned (see neural.py)."""
    encs = tokenizer.encode_batch([truncate(str(t)) for t in texts], add_special_tokens=False)
    return [head_tail_ids(e.ids, max_len, head_tokens, cls_id, sep_id) for e in encs]


def load_tokenizer(path: str | Path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))
    tok.no_truncation()
    tok.no_padding()
    return tok.compile() if hasattr(tok, "compile") else tok


class OnnxDetector:
    """`score(texts) -> P(attack)` and `predict(texts)` from an exported model directory."""

    def __init__(self, model_dir: str | Path, model_file: str = "model.onnx", threads: int | None = None):
        import onnxruntime as ort

        self.model_dir = Path(model_dir)
        self.meta = json.loads((self.model_dir / "metadata.json").read_text())
        self.threshold = float(self.meta["threshold"])
        self.max_len = int(self.meta["max_len"])
        self.head_tokens = int(self.meta["head_tokens"])
        self.cls_id, self.sep_id, self.pad_id = (int(self.meta[k]) for k in ("cls_id", "sep_id", "pad_id"))

        self.tokenizer = load_tokenizer(self.model_dir / "tokenizer.json")

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(self.model_dir / model_file), opts,
                                            providers=["CPUExecutionProvider"])

    def encode(self, texts) -> list[list[int]]:
        return encode_ids(self.tokenizer, texts, self.max_len, self.head_tokens, self.cls_id, self.sep_id)

    def _run(self, batch: list[list[int]]) -> np.ndarray:
        width = max(map(len, batch))
        inp = np.full((len(batch), width), self.pad_id, dtype=np.int64)
        att = np.zeros((len(batch), width), dtype=np.int64)
        for r, ids in enumerate(batch):
            inp[r, : len(ids)], att[r, : len(ids)] = ids, 1
        logits = self.session.run(["logits"], {"input_ids": inp, "attention_mask": att})[0]
        z = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p[:, 1] / p.sum(axis=1)

    def score(self, texts, batch_size: int = 32) -> np.ndarray:
        ids = self.encode(texts)
        order = np.argsort([len(x) for x in ids])       # length-sorted = less padding
        out = np.zeros(len(ids))
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            out[idx] = self._run([ids[i] for i in idx])
        return out

    def predict(self, texts) -> list[dict]:
        scores = self.score(texts)
        return [{"score": float(s), "is_injection": bool(s >= self.threshold)} for s in scores]
