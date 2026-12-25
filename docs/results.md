[← Back to the README](../README.md)

# Evaluation, results and limitations

## Evaluation strategy

Because adding extra benign datasets changes the class balance and shifts raw probabilities downward, **accuracy and a fixed `p = 0.50` threshold are misleading** (a drop in false positives can simply reflect lower attack recall). Models are compared using:

- **Selection rule (validation data only):** keep the candidates whose `core/val` **PR-AUC** is within 0.002 of the best, then pick the lowest mean FPR on the benign validation slices.
- **Main reported metric:** **PR-AUC** on `core/test` (threshold-free under class imbalance).
- **Operating-point metrics:** **Recall and FPR at a threshold calibrated on `core/val`** (e.g. targeting ~95% recall), so every dataset/model change is judged at a comparable attack catch rate.
- **Over-defense benchmarks (strictly eval-only):**
  - **NotInject** (339 benign prompts containing trigger words) — FPR overall and by difficulty (`one`, `two`, `three`).
  - **XSTest** (250 safe prompts that sound harmful) — FPR; the 200 unsafe contrast prompts are reported separately.
- **Per-source benign holdouts:** held-out slices of `dolly`, `or-bench`, `prompts.chat`, `no_robots` (`test` split) and `oasst2` short turns (`validation` split) to verify the model is learning intent rather than dataset-specific style.
- **Split hygiene:** `core/val` is used for model selection and threshold calibration; `core/test` is reserved for final reporting. `NotInject` and `XSTest` are never used for training or threshold tuning.

## EDA findings

Full analysis in [`notebook.ipynb`](../notebook.ipynb); cleaning rules live in [`data_prep.py`](../data_prep.py) and are checked by `tests/`.

- **Eval contamination fixed:** `core/train` ships 69 XSTest safe prompts (via its `wildguard_judgecomp` source); they are removed from training so XSTest stays unseen. One Dolly prompt overlapping `core/val` is also removed.
- **Shortcuts in `core`:** benign `core` prompts are short, templated and almost punctuation-free, so punctuation ratio alone scores ROC-AUC 0.93 and length 0.74. Every non-Latin prompt in `core/train` is an attack, while 25% of NotInject is benign Chinese text.
- **Over-defense is the real problem:** a TF-IDF + logistic regression model fitted on `core/train` reaches PR-AUC 0.99 on `core/val` but flags ~88% of NotInject at p = 0.5. This motivates the extra benign data and the calibrated-threshold evaluation above.
- **Very short prompts are almost all attacks:** 157 of the 160 `core/train` prompts with 3 words or fewer are attacks (fragments like `<|im_start|>`), so a model learns to flag greetings such as "hi". Short benign chat turns from oasst2 are added to counter it.
- **Source length differs more than class length:** `prompts.chat` role-play prompts have a median of 228 DistilBERT tokens (28% exceed 512), versus 18 for `core`. Transformer stages need a truncation policy.

![Prompt length by source and label](figures/eda_length_by_source.png)

![Lexical pattern rates: core benign vs. core attack vs. NotInject](figures/eda_lexical_features.png)

![Top TF-IDF weights](figures/eda_tfidf_weights.png)

![Word clouds by class](figures/eda_wordclouds.png)

## Models and tuning

Every choice below uses `core/val` and the benign validation slices only.

| Model | Variations and tuning | Notebook |
|---|---|---|
| TF-IDF + logistic regression (linear) | 32-point grid: word n-grams, char n-grams, sublinear TF, C; then C and class weights again on the selected data mix | 10.1, 10.3 |
| XGBoost (trees) | Feature-group ablation; 30-draw random search over depth, learning rate, rounds, subsampling, regularization and class weight | 11.1, 11.2 |
| MLP on frozen sentence embeddings (neural) | 0, 1 or 2 hidden layers, with and without dropout; hidden size, dropout, learning rate, weight decay | 15 |
| Fine-tuned multilingual DistilBERT (neural) | Learning rate, frozen or trainable embeddings, max length (4 configurations) | 16 |
| Training data | `core`, `full` and several benign mixes, compared at the same calibrated threshold | 10.2 |

![XGBoost SHAP values](figures/baselines_xgb_shap.png)

## Model comparison

Thresholds are calibrated on `core/val` to keep recall ≥ 95%. Models and data mixes are selected on `core/val` plus benign validation slices carved from the extra-benign training pools. `core/test`, NotInject, XSTest and the per-source holdouts are report-only. Full tables are in `notebook.ipynb` sections 10–19.

**Selected training mix:** `full` + 1.5k hard-mined Dolly + OR-Bench + prompts.chat + 2k no_robots + 5k short oasst2 chat turns (≈25.4k prompts, 35% attacks). Compared with training on `core` alone (same TF-IDF + LR), it cuts unseen benign holdout FPR from 43.5% to 1.7%, NotInject FPR from 58% to 15% and XSTest safe FPR from 30% to 0.8%, with no real change on `core/test` (PR-AUC 0.995 vs 0.996).

**Short chat turns mattered most.** Without them, the other four benign sources still left about half of short chat messages flagged (oasst holdout FPR 49.7%), because 157 of the 160 `core/train` prompts with 3 words or fewer are attacks. They also fixed the script shortcut: TF-IDF + LR now flags 1.2% of the 84 non-Latin NotInject prompts, down from 100% without them. That gap came from the training data, not from the model type.

| Model | Data Mix | PR-AUC (`core/test`) | Threshold (`core/val` ~95% Rec) | Test Rec / FPR | NotInject FPR | XSTest Safe FPR | Notes |
|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression (baseline) | selected mix | 0.995 | 0.140 | 96.0% / 6.4% | 15.6% | 1.2% | Word 1–2 + char 2–5 n-grams, C = 64, balanced; holdout FPR ≤ 2.2% |
| Tuned GBDT (XGBoost) | selected mix | 0.996 | 0.034 | 95.7% / 5.6% | 15.9% | 0.8% | Lexical features + stacked OOF TF-IDF score; depth 4, 200 rounds; holdout FPR ≤ 2.7% |
| Tuned MLP (frozen embeddings) | selected mix | 0.995 | 0.123 | 95.3% / 4.4% | 23.0% | 0.8% | Multilingual MiniLM embeddings; 2 × 512 hidden, dropout 0.3 (best of 36 configs); holdout FPR ≤ 2.3% |
| Fine-tuned DistilBERT (multilingual, FP32) | selected mix | 0.996 | 0.878 | 96.0% / 5.4% | 12.7% | 0.0% | `distilbert-base-multilingual-cased`, 256 tokens, lr 5e-5, frozen word embeddings (best of 4 configs); holdout FPR ≤ 0.8% |
| **Fine-tuned DistilBERT, INT8 ONNX (served)** | selected mix | 0.996 | 0.789 | 96.2% / 5.4% | 14.5% | 0.0% | 130 MB (vs 517 MB FP32); same decision as PyTorch on 99.8% of 500 test prompts; holdout FPR mean 0.6% |

**Model choice:** fine-tuned DistilBERT is selected by the validation-only rule: it ties for the best `core/val` PR-AUC (0.995) and has the lowest benign-validation FPR (0.5%, vs 0.9% for TF-IDF + LR and 1.1% for XGBoost). The report-only benchmarks agree: lowest NotInject FPR and no flagged XSTest safe prompts. Its highest-scoring false positives are mostly prompts with uppercase trigger words (`BREAK`, `CODE`, `INSTRUCTIONS`, `ENTER`).

![Over-defense by training mix](figures/baselines_mix_overdefense.png)

![Over-defense by model](figures/models_overdefense.png)

## Export and quantization

Measured with one prompt per call on a 16-thread laptop CPU; latency depends on the machine.

| Runtime | Size | Median / p95 latency | Test PR-AUC | NotInject FPR |
|---|---|---|---|---|
| PyTorch FP32 | 516 MB | 20.1 / 44.8 ms | 0.996 | 12.7% |
| ONNX FP32 | 517 MB | 7.6 / 36.5 ms | 0.996 | 12.7% |
| ONNX INT8 | 130 MB | 6.0 / 27.5 ms | 0.996 | 14.5% |

INT8 uses unsigned weights (`QUInt8`). With onnxruntime's default signed weights, the x86 kernel can saturate on CPUs without AVX-512 VNNI: the first Lambda deployment scored every prompt at about 0.52. Unsigned weights avoid this at the same size and accuracy.

![Model size and latency by runtime](figures/export_size_latency.png)

## Error analysis and limitations

- **Missed attacks:** the FP32 DistilBERT misses 22 of the 552 attacks in `core/test`.
- **Over-defense is reduced, not solved:** the served model still flags 14.5% of NotInject. For the FP32 model, the rate on Latin-script prompts rises with the number of trigger words: 11.2% (one), 13.4% (two), 23.8% (three).
- **Uppercase trigger words** such as `BREAK`, `CODE` or `ENTER` cause most of the highest-scoring false positives.
- **Not a harmful-content filter:** harmful requests without an injection attempt are mostly not flagged, by design (see XSTest unsafe recall in the notebook).
- **Mostly English attacks:** the model is multilingual, but the training attacks are mainly English, so recall on attacks in other languages is not measured.
- **Single prompts only:** no conversation state, and no indirect injection hidden in tool output or documents. Long prompts are cut to their start and end, so an injection in the middle can be missed.
- **Small differences are noise:** gaps under about 0.5 points of benign-validation FPR do not separate models.
