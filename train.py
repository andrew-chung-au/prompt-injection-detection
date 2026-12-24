"""Train the final models and write the serving artifact, without the notebook sweeps.

    uv run python train.py                    # fine-tuned DistilBERT -> INT8 ONNX in models/detector/
    uv run python train.py --benchmark        # + PyTorch FP32 vs ONNX FP32 vs ONNX INT8 table
    uv run python train.py --checkpoint DIR   # export an existing fine-tuned checkpoint (no training)
    uv run python train.py --model xgb        # quick check: tuned XGBoost baseline (~3 min on CPU)

All settings below were selected in notebook.ipynb (sections 10, 11 and 16). The
decision threshold is recalibrated on core/val for the exported INT8 model,
because quantization shifts the scores slightly. core/test, NotInject, XSTest
and the benign holdouts are reported only.

Fine-tuning takes ~20 min on a 4 GB laptop GPU and several hours on CPU. A
checkpoint already in models/ for the same config and training data is reused.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import data_prep
import eval_utils as E
from baselines import HARD_MINING_CFG, LexicalXGB, selected_training_mix

MODELS = Path("models")
DETECTOR_DIR = MODELS / "detector"

# Notebook section 10.3: TF-IDF + LR on the selected mix (also the stacked feature inside XGBoost)
LR_CFG = {**HARD_MINING_CFG, "C": 64, "class_weight": "balanced"}
# Notebook section 11: feature set (lexical + stacked TF-IDF score) and the selected random-search draw
XGB_KW = dict(use_tfidf_oof=True, svd_components=0, num_boost_round=200,
              params=dict(max_depth=4, eta=0.1, subsample=0.85, colsample_bytree=0.8, min_child_weight=10,
                          reg_lambda=0.1, reg_alpha=0.0, scale_pos_weight=1.0))

# Notebook section 16: selected from the GPU fine-tuning sweep
FINAL_FT_KW = dict(lr=5e-5)

REPORT_COLS = ["threshold", "val_pr_auc", "bval_fpr_mean", "test_pr_auc", "test_recall", "test_fpr",
               "notinject_fpr", "notinject_fpr_latin", "notinject_fpr_non_latin", "xstest_safe_fpr",
               "holdout_fpr_mean"]


def load_data():
    ds = data_prep.build_datasets()
    fit_pools, benign_val = data_prep.benign_val_split(ds)
    train = selected_training_mix(ds, fit_pools)
    print(f"training mix: {len(train):,} prompts, {train['label'].mean():.1%} attacks")
    return ds, benign_val, train


def _jsonable(row: dict) -> dict:
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in row.items()}


def train_xgb(ds, benign_val, train) -> dict:
    t0 = time.perf_counter()
    model = LexicalXGB(tfidf_kwargs=LR_CFG, **XGB_KW).fit(train["text"], train["label"])
    row = E.evaluate(model, ds, "XGBoost (lexical + TF-IDF OOF)", benign_val)
    out = MODELS / "xgb"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    (out / "metadata.json").write_text(json.dumps(
        {"threshold": row["threshold"], "metrics": _jsonable(row), "created": str(date.today())}, indent=2))
    print(f"trained + evaluated in {time.perf_counter() - t0:.0f}s -> {out}/")
    return row


def train_distilbert(ds, benign_val, train, checkpoint: Path | None = None, benchmark: bool = False) -> list[dict]:
    from export_onnx import export_fp32, latency_ms, quantize_int8, size_mb, write_model_dir
    from detector import OnnxDetector
    from neural import FineTuneConfig, FineTunedTransformer, checkpoint_path, device

    FINAL_FT = FineTuneConfig(**FINAL_FT_KW)

    if checkpoint is None:
        print(f"fine-tuning on {device()} (reuses a matching checkpoint in models/ if present)")
        FineTunedTransformer.fit_or_load(FINAL_FT, train["text"], train["label"].values,
                                              ds.val["text"], ds.val["label"].values)
        checkpoint = checkpoint_path(FINAL_FT, train["text"], train["label"].values)
    print(f"checkpoint: {checkpoint}")

    work = MODELS / "onnx"
    t0 = time.perf_counter()
    fp32 = export_fp32(checkpoint, work / "model_fp32.onnx")
    int8 = quantize_int8(fp32, work / "model_int8.onnx")
    print(f"exported + quantized in {time.perf_counter() - t0:.0f}s: "
          f"FP32 {size_mb(fp32):.0f} MB -> INT8 {size_mb(int8):.0f} MB")

    write_model_dir(checkpoint, int8, DETECTOR_DIR, {"precision": "int8", "weight_type": "uint8"})
    det = OnnxDetector(DETECTOR_DIR)
    row = E.evaluate(det, ds, "DistilBERT, ONNX INT8", benign_val)
    row["size_mb"] = size_mb(int8)

    rows = [row]
    if benchmark:
        sample = ds.test.sample(200, random_state=data_prep.SEED)["text"]
        row.update(latency_ms(det.score, sample))
        det32 = OnnxDetector(DETECTOR_DIR, model_file=str(fp32.resolve()))   # same tokenizer, FP32 weights
        r32 = E.evaluate(det32, ds, "DistilBERT, ONNX FP32", benign_val)
        r32.update(size_mb=size_mb(fp32), **latency_ms(det32.score, sample))
        # PyTorch on CPU too, so all three rows are timed on the hardware the API runs on
        ft_cpu = FineTunedTransformer.load(checkpoint, device_name="cpu")
        rpt = E.evaluate(ft_cpu, ds, "DistilBERT, PyTorch FP32", benign_val)
        rpt.update(size_mb=size_mb(checkpoint / "model.safetensors"), **latency_ms(ft_cpu.score, sample))
        rows = [rpt, r32, row]

    meta = json.loads((DETECTOR_DIR / "metadata.json").read_text())
    meta.update(threshold=row["threshold"], target_recall=E.TARGET_RECALL,
                metrics=_jsonable({k: row[k] for k in REPORT_COLS + ["test_roc_auc", "xstest_unsafe_recall",
                                                                     *[f"holdout_fpr_{s}" for s in E.HOLDOUT_SOURCES]]}),
                created=str(date.today()))
    (DETECTOR_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    if benchmark:
        (DETECTOR_DIR / "benchmark.json").write_text(json.dumps([_jsonable(r) for r in rows], indent=2))
    print(f"serving artifact -> {DETECTOR_DIR}/ (model.onnx, tokenizer.json, metadata.json)")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["distilbert", "xgb"], default="distilbert")
    ap.add_argument("--checkpoint", type=Path, help="export this fine-tuned checkpoint instead of training")
    ap.add_argument("--benchmark", action="store_true", help="compare PyTorch FP32, ONNX FP32 and ONNX INT8")
    args = ap.parse_args(argv)

    ds, benign_val, train = load_data()
    if args.model == "xgb":
        rows = [train_xgb(ds, benign_val, train)]
    else:
        rows = train_distilbert(ds, benign_val, train, args.checkpoint, args.benchmark)

    cols = REPORT_COLS + [c for c in ["size_mb", "latency_median_ms", "latency_p95_ms"] if c in rows[0]]
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(E.results_table(rows, cols).T)


if __name__ == "__main__":
    main()
