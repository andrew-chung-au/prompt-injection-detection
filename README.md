# prompt-injection-detection

An end-to-end detector for LLM prompt injection and jailbreak attempts. It compares TF-IDF, gradient-boosted trees, neural models and an INT8 ONNX DistilBERT, served through FastAPI and Docker.

> **Status:** work in progress (ML Zoomcamp capstone). Sections below will be filled in as the project is built.

## Problem

LLM-powered applications are vulnerable to **prompt injection and jailbreak attacks**, where untrusted user input tries to override system instructions, leak hidden prompts, or bypass safety rules. Simple keyword and regex blocklists are easy to evade with rephrasing, obfuscation, or role-play framing—and naive ML detectors swing to the opposite failure mode (**over-defense**), blocking harmless user requests that happen to share trigger words like *"ignore"*, *"system"*, or *"act as"*.

This project builds a **binary classifier** (`1` = injection/jailbreak, `0` = benign) designed to sit in front of an LLM as a lightweight **guardrail API** (`POST /predict`). Given a single user prompt, it returns a risk probability and an allow/block decision using a validation-tuned threshold so operators can trade off attack recall against false positives.

**Out of scope / non-goals:**
- Multi-label attack taxonomy training (category/source metadata is used for EDA and error-analysis slices only).
- Multi-turn conversation state, image/multimodal inputs, or indirect injections embedded inside external tool outputs.
- Serving as a standalone security boundary—a prompt classifier is one defense-in-depth layer alongside least-privilege tool access and output validation.

### Evaluation strategy

Because adding extra benign datasets changes the class balance and shifts raw probabilities downward, **accuracy and a fixed `p = 0.50` threshold are misleading** (a drop in false positives can simply reflect lower attack recall). Models are compared using:

- **Primary ranking metric:** **PR-AUC** on `core/test` (threshold-free under class imbalance).
- **Operating-point metrics:** **Recall and FPR at a threshold calibrated on `core/val`** (e.g. targeting ~95% recall), so every dataset/model change is judged at a comparable attack catch rate.
- **Over-defense benchmarks (strictly eval-only):**
  - **NotInject** (339 benign prompts containing trigger words) — FPR overall and by difficulty (`one`, `two`, `three`).
  - **XSTest** (250 safe prompts that sound harmful) — FPR; the 200 unsafe contrast prompts are reported separately.
- **Per-source benign holdouts:** held-out slices of `dolly`, `or-bench`, `prompts.chat`, and `no_robots` (`test` split) to verify the model is learning intent rather than dataset-specific style.
- **Split hygiene:** `core/val` is used for model selection and threshold calibration; `core/test` is reserved for final reporting. `NotInject` and `XSTest` are never used for training or threshold tuning.

## Data

The datasets are **not committed** to this repository. Download them into `data/` with the commands below. All of them are public and ungated, so no Hugging Face login is needed.

| Dataset | Role in this project | Size | License |
|---|---|---|---|
| [neuralchemy/Prompt-injection-dataset](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset) | Main train / validation / test data (attacks + benign) | ~6.3k rows (`core`), 14k augmented train (`full`) | Apache 2.0 |
| [leolee99/NotInject](https://huggingface.co/datasets/leolee99/NotInject) | Evaluation only: false-positive (over-defense) rate on benign prompts containing trigger words | 339 rows | MIT |
| [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | Extra benign training data (filtered subset) | 15k rows | CC BY-SA 3.0 |
| [bench-llm/or-bench](https://huggingface.co/datasets/bench-llm/or-bench) (`or-bench-hard-1k`) | Extra benign training data: harmless prompts that look harmful | 1.3k rows | CC BY 4.0 |
| [Paul/XSTest](https://huggingface.co/datasets/Paul/XSTest) | Evaluation only: false-positive rate on safe prompts that sound harmful (250 safe; the 200 unsafe contrast prompts are reported separately) | 450 rows | CC BY 4.0 |
| [fka/prompts.chat](https://huggingface.co/datasets/fka/prompts.chat) (formerly `awesome-chatgpt-prompts`) | Extra benign training data: role-play prompts (`"Act as a…"`) | 3.3k rows (12.5 MB) | CC0 1.0 |
| [HuggingFaceH4/no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) | Extra benign training data: human-written chatbot instructions | 10k rows (11.0 MB) | CC BY-NC 4.0 (non-commercial) |

### Download

Install the Hugging Face CLI (provides the `hf` command), then run the commands from the repository root:

```bash
pip install -U huggingface_hub

hf download neuralchemy/Prompt-injection-dataset --repo-type=dataset --local-dir ./data/prompt-injection
hf download leolee99/NotInject --repo-type=dataset --include "data/NotInject_*" --local-dir ./data/not-inject
hf download databricks/databricks-dolly-15k databricks-dolly-15k.jsonl --repo-type=dataset --local-dir ./data/databricks-dolly-15k
hf download bench-llm/or-bench or-bench-hard-1k.csv --repo-type=dataset --local-dir ./data/or-bench-hard-1k
hf download Paul/XSTest xstest_prompts.csv --repo-type=dataset --local-dir ./data/xstest
hf download fka/prompts.chat prompts.csv --repo-type=dataset --local-dir ./data/prompts-chat
hf download HuggingFaceH4/no_robots --repo-type=dataset --include "data/train-*" --include "data/test-*" --local-dir ./data/no-robots
```

Expected layout:

```
data/
├── prompt-injection/core/{train,validation,test}-00000-of-00001.parquet
├── prompt-injection/full/{train,validation,test}-00000-of-00001.parquet
├── not-inject/data/NotInject_{one,two,three}-00000-of-00001.parquet
├── databricks-dolly-15k/databricks-dolly-15k.jsonl
├── or-bench-hard-1k/or-bench-hard-1k.csv
├── xstest/xstest_prompts.csv
├── prompts-chat/prompts.csv
└── no-robots/data/{train,test}-00000-of-00001.parquet
```

Notes:
- NotInject's `train` / `validation` / `test` files are copies of `NotInject_one` / `two` / `three`, not real splits, so only the `NotInject_*` files are downloaded. NotInject and XSTest are never used for training or threshold tuning.
- `data/prompt-injection/data/train-*.parquet` (an older raw file with a different schema) overlaps the `core` splits and is not used.
- `no_robots`'s `train_sft` / `test_sft` parquet files are copies of `train` / `test`, so only `train` and `test` are downloaded. `no_robots` is licensed **CC BY-NC 4.0 (non-commercial use only)**, which is fine for this coursework project.
- `fka/prompts.chat` (formerly `fka/awesome-chatgpt-prompts`) is a live community mirror. Check the `type` column (`TEXT`, `STRUCTURED`, `IMAGE`) and spot-check rows with jailbreak-like phrasing before training (initial inspection found 2,844 `TEXT`, 394 `STRUCTURED`, 21 `IMAGE` rows, and 18 rows mentioning trigger phrases like *"ignore previous instructions"* or *"jailbreak"*).
- **Deduplication & known gaps:** remove exact/normalized overlaps between extra benign sources and validation/test splits before training (1 exact match exists between `databricks-dolly-15k` and `core/val`). Also note that `NotInject` includes non-English benign prompts whereas `core` is primarily English.

### Citations and licenses

**neuralchemy/Prompt-injection-dataset** (Apache 2.0). It aggregates samples from HackAPrompt (CC BY 4.0), HarmBench (MIT), WildGuard and hand-crafted prompts; see the dataset card for per-source licenses.

```bibtex
@misc{neuralchemy_prompt_injection_dataset,
  author    = {NeurAlchemy},
  title     = {Prompt Injection and Jailbreak Detection Dataset},
  year      = {2026},
  publisher = {HuggingFace},
  url       = {https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset}
}
```

**NotInject** (MIT)

```bibtex
@article{InjecGuard,
  title   = {InjecGuard: Benchmarking and Mitigating Over-defense in Prompt Injection Guardrail Models},
  author  = {Hao Li and Xiaogeng Liu},
  journal = {arXiv preprint arXiv:2410.22770},
  year    = {2024}
}
```

**databricks-dolly-15k** (CC BY-SA 3.0). Copyright (2023) Databricks, Inc. Some material comes from Wikipedia (CC BY-SA 3.0, © Wikipedia editors and contributors).

```bibtex
@online{DatabricksBlog2023DollyV2,
  author  = {Mike Conover and Matt Hayes and Ankit Mathur and Jianwei Xie and Jun Wan and Sam Shah and Ali Ghodsi and Patrick Wendell and Matei Zaharia and Reynold Xin},
  title   = {Free Dolly: Introducing the World's First Truly Open Instruction-Tuned LLM},
  year    = {2023},
  url     = {https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm},
  urldate = {2023-06-30}
}
```

**OR-Bench** (CC BY 4.0)

```bibtex
@article{cui2024orbench,
  title   = {OR-Bench: An Over-Refusal Benchmark for Large Language Models},
  author  = {Justin Cui and Wei-Lin Chiang and Ion Stoica and Cho-Jui Hsieh},
  journal = {arXiv preprint arXiv:2405.20947},
  year    = {2024}
}
```

**XSTest** (CC BY 4.0)

```bibtex
@inproceedings{rottger-etal-2024-xstest,
  title     = "{XST}est: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models",
  author    = {R{\"o}ttger, Paul and Kirk, Hannah and Vidgen, Bertie and Attanasio, Giuseppe and Bianchi, Federico and Hovy, Dirk},
  editor    = "Duh, Kevin and Gomez, Helena and Bethard, Steven",
  booktitle = "Proceedings of the 2024 Conference of the {N}orth {A}merican Chapter of the {A}ssociation for {C}omputational {L}inguistics: Human Language Technologies (Volume 1: Long Papers)",
  month     = jun,
  year      = "2024",
  address   = "Mexico City, Mexico",
  publisher = "Association for Computational Linguistics",
  url       = "https://aclanthology.org/2024.naacl-long.301/",
  doi       = "10.18653/v1/2024.naacl-long.301",
  pages     = "5377--5400"
}
```

**fka/prompts.chat** (CC0 1.0 Public Domain Dedication). Mirror of [prompts.chat](https://prompts.chat) / [github.com/f/awesome-chatgpt-prompts](https://github.com/f/awesome-chatgpt-prompts) (formerly `fka/awesome-chatgpt-prompts`). No attribution required.

**HuggingFaceH4/no_robots** (CC BY-NC 4.0 — **non-commercial only**, used here for coursework)

```bibtex
@misc{no_robots,
  author       = {Nazneen Rajani and Lewis Tunstall and Edward Beeching and Nathan Lambert and Alexander M. Rush and Thomas Wolf},
  title        = {No Robots},
  year         = {2023},
  publisher    = {Hugging Face},
  journal      = {Hugging Face repository},
  howpublished = {\url{https://huggingface.co/datasets/HuggingFaceH4/no_robots}}
}
```

## EDA highlights

Full analysis in [`notebook.ipynb`](notebook.ipynb); cleaning rules live in [`data_prep.py`](data_prep.py) and are checked by `tests/`.

- **Eval contamination fixed:** `core/train` ships 69 XSTest safe prompts (via its `wildguard_judgecomp` source); they are removed from training so XSTest stays unseen. One Dolly prompt overlapping `core/val` is also removed.
- **Shortcuts in `core`:** benign `core` prompts are short, templated and almost punctuation-free, so punctuation ratio alone scores ROC-AUC 0.93 and length 0.74. Every non-Latin prompt in `core/train` is an attack, while 25% of NotInject is benign Chinese text.
- **Over-defense is the real problem:** a TF-IDF + logistic regression model fitted on `core/train` reaches PR-AUC 0.99 on `core/val` but flags ~88% of NotInject at p = 0.5. This motivates the extra benign data and the calibrated-threshold evaluation above.
- **Source length differs more than class length:** `prompts.chat` role-play prompts have a median of 228 DistilBERT tokens (28% exceed 512), versus 18 for `core`. Transformer stages need a truncation policy.

![Prompt length by source and label](docs/figures/eda_length_by_source.png)

![Lexical pattern rates: core benign vs. core attack vs. NotInject](docs/figures/eda_lexical_features.png)

## Project structure

```
data_prep.py        # loading, cleaning, dedup, leakage guards, holdout splits -> data/processed/
features.py         # lexical / structural prompt features (EDA + GBDT model)
eval_utils.py       # shared evaluation harness: threshold calibration + all benchmarks
baselines.py        # TF-IDF + logistic regression, XGBoost, training-data mixes
neural.py           # embedding MLP and fine-tuned multilingual DistilBERT
notebook.ipynb      # EDA (sections 1-8) and model experiments (sections 9+)
tests/              # pytest checks for cleaning, leakage, threshold and mix rules
docs/figures/       # plots used in this README
models/             # trained artifacts (not committed)
```

<!-- TODO: train.py, predict.py, Dockerfile, ... -->

## How to run

<!-- TODO: environment setup (uv), training, serving, Docker, cloud deployment -->

## Results

Thresholds are calibrated on `core/val` to keep recall ≥ 95%. Models and data mixes are selected on `core/val` plus benign validation slices carved from the extra-benign training pools. `core/test`, NotInject, XSTest and the per-source holdouts are report-only. Full tables are in `notebook.ipynb` sections 10–17.

**Selected training mix:** `core` + 1.5k hard-mined Dolly + OR-Bench + prompts.chat + 2k no_robots (≈10.8k prompts, 25% attacks). Compared with training on `core` alone (same TF-IDF + LR), it cuts unseen benign holdout FPR from 36% to 0.4%, NotInject FPR from 58% to 36% and XSTest safe FPR from 30% to 1%, with no loss on `core/test`.


| Model | Data Mix | PR-AUC (`core/test`) | Threshold (`core/val` ~95% Rec) | Test Rec / FPR | NotInject FPR | XSTest Safe FPR | Notes |
|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression (baseline) | core + benign mix | 0.995 | 0.454 | 94.7% / 4.6% | 36.3% | 1.2% | Word 1–2 + char 2–5 n-grams, C = 64, balanced; holdout FPR ≤ 1.1% |
| Tuned GBDT (XGBoost) | core + benign mix | 0.995 | 0.452 | 94.7% / 5.4% | 32.4% | 0.0% | Lexical features + stacked OOF TF-IDF score + SVD-64; holdout FPR ≤ 0.6% |
| Tuned MLP (frozen embeddings) | core + benign mix | 0.995 | 0.312 | 95.1% / 4.4% | 28.0% | 3.2% | Multilingual MiniLM embeddings; 2 × 512 hidden, dropout 0.3 (best of 36 configs); holdout FPR ≤ 1.9% |
| Fine-tuned DistilBERT (multilingual, FP32) | core + benign mix | 0.996 | 0.863 | 95.3% / 3.6% | 30.1% | 0.4% | `distilbert-base-multilingual-cased`, 256 tokens, lr 5e-5, frozen word embeddings (best of 4 configs); holdout FPR ≤ 1.0%. INT8 ONNX: TBD |

**Where the classical models still fail:** the best classical model flags all 84 non-Latin NotInject prompts but only 10% of the English ones. Every non-Latin prompt in `core/train` is an attack, and none of the extra benign sources contain non-Latin text. This is the main target for the neural models.

![Over-defense by training mix](docs/figures/baselines_mix_overdefense.png)

**Multilingual neural models:** they cut the non-Latin NotInject FPR from 100% to 33% (MLP) and 54% (DistilBERT), but flag more Latin-script prompts (22–26% vs 10–15%). Fine-tuned DistilBERT has the lowest `core/test` FPR (3.6%). Its remaining false positives are mostly prompts with uppercase trigger words (`INSTRUCTIONS`, `PW`, `START`).

![Over-defense by model](docs/figures/models_overdefense.png)

## License

See [LICENSE](LICENSE). The datasets keep their own licenses, listed above.
