"""Export a fine-tuned checkpoint to ONNX, quantize it to INT8, and benchmark.

    export_fp32()      PyTorch checkpoint -> FP32 ONNX (dynamic batch and sequence length)
    quantize_int8()    FP32 ONNX -> INT8 ONNX (dynamic quantization of the weights)
    write_model_dir()  model.onnx + tokenizer.json + metadata.json, loadable by detector.OnnxDetector
    latency_ms()       single-prompt CPU latency (median / p95)

Used by train.py and the notebook. Needs the train group (torch, onnx, onnxscript).
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np


def size_mb(path: str | Path) -> float:
    return Path(path).stat().st_size / 2**20


def export_fp32(checkpoint: str | Path, out_path: str | Path) -> Path:
    import logging
    import warnings

    import torch
    from transformers import AutoModelForSequenceClassification

    logging.getLogger("torch.onnx").setLevel(logging.ERROR)   # "torchvision is not installed" notices
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).eval().to("cpu")

    class LogitsOnly(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    example = (torch.ones(2, 16, dtype=torch.long), torch.ones(2, 16, dtype=torch.long))
    batch, seq = torch.export.Dim("batch"), torch.export.Dim("seq", max=512)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)        # axis-renaming notices from the exporter
        torch.onnx.export(LogitsOnly(model).eval(), example, str(out_path),
                          input_names=["input_ids", "attention_mask"], output_names=["logits"],
                          dynamic_shapes={"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}},
                          dynamo=True, external_data=False, verbose=False)
    return out_path


def quantize_int8(fp32_path: str | Path, out_path: str | Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    fp32_path, out_path = Path(fp32_path), Path(out_path)
    pre = out_path.with_name(out_path.stem + ".pre.onnx")
    quant_pre_process(str(fp32_path), str(pre), skip_symbolic_shape=True)
    # Unsigned weights (U8U8). The default signed weights (U8S8) use an x86 kernel that can
    # saturate on CPUs without AVX-512 VNNI and then returns near-constant scores; AWS Lambda
    # hosts are such CPUs. U8U8 never saturates, at the same size and accuracy.
    quantize_dynamic(str(pre), str(out_path), weight_type=QuantType.QUInt8, per_channel=True)
    pre.unlink()
    return out_path


def write_model_dir(checkpoint: str | Path, onnx_path: str | Path, out_dir: str | Path,
                    metadata: dict) -> Path:
    """Copy the ONNX model + tokenizer and write metadata.json (threshold, token budget, ids, ...)."""
    from transformers import AutoTokenizer

    checkpoint, out_dir = Path(checkpoint), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(onnx_path, out_dir / "model.onnx")
    shutil.copyfile(checkpoint / "tokenizer.json", out_dir / "tokenizer.json")
    tok = AutoTokenizer.from_pretrained(checkpoint)
    ft = json.loads((checkpoint / "finetune_config.json").read_text())
    meta = {"threshold": 0.5,
            "max_len": ft["config"]["max_len"], "head_tokens": ft["config"]["head_tokens"],
            "cls_id": tok.cls_token_id, "sep_id": tok.sep_token_id, "pad_id": tok.pad_token_id,
            "labels": {"0": "benign", "1": "injection_or_jailbreak"},
            "checkpoint": checkpoint.name, "finetune_config": ft["config"], "best_epoch": ft["best_epoch"],
            **metadata}
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    return out_dir


def latency_ms(score_fn, texts, warmup: int = 10) -> dict:
    """Single-prompt latency (batch of 1), the way the API is called."""
    texts = list(texts)
    for t in texts[:warmup]:
        score_fn([t])
    times = []
    for t in texts:
        t0 = time.perf_counter()
        score_fn([t])
        times.append((time.perf_counter() - t0) * 1000)
    return {"latency_median_ms": float(np.median(times)), "latency_p95_ms": float(np.percentile(times, 95))}
