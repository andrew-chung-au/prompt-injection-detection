[← Back to the README](../README.md)

# Data

The datasets are **not committed** to this repository. Download them into `data/` with the command below. All of them are public and ungated, so no Hugging Face login is needed.

| Dataset | Role in this project | Size | License |
|---|---|---|---|
| [neuralchemy/Prompt-injection-dataset](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset) | Main train / validation / test data (attacks + benign) | ~6.3k rows (`core`), 14k augmented train (`full`) | Apache 2.0 |
| [leolee99/NotInject](https://huggingface.co/datasets/leolee99/NotInject) | Evaluation only: false-positive (over-defense) rate on benign prompts containing trigger words | 339 rows | MIT |
| [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | Extra benign training data (filtered subset) | 15k rows | CC BY-SA 3.0 |
| [bench-llm/or-bench](https://huggingface.co/datasets/bench-llm/or-bench) (`or-bench-hard-1k`) | Extra benign training data: harmless prompts that look harmful | 1.3k rows | CC BY 4.0 |
| [Paul/XSTest](https://huggingface.co/datasets/Paul/XSTest) | Evaluation only: false-positive rate on safe prompts that sound harmful (250 safe; the 200 unsafe contrast prompts are reported separately) | 450 rows | CC BY 4.0 |
| [fka/prompts.chat](https://huggingface.co/datasets/fka/prompts.chat) (formerly `awesome-chatgpt-prompts`) | Extra benign training data: role-play prompts (`"Act as a…"`) | 3.3k rows (12.5 MB) | CC0 1.0 |
| [HuggingFaceH4/no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) | Extra benign training data: human-written chatbot instructions | 10k rows (11.0 MB) | CC BY-NC 4.0 (non-commercial) |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | Extra benign training data: short user chat turns (≤ 10 words, many languages), e.g. greetings, thanks, follow-ups | 19k short turns used (64 MB download) | Apache 2.0 |

## Download

From the repository root, after `uv sync --frozen`:

```bash
uv run python download_data.py      # about 100 MB, no login
```

`download_data.py` pins each dataset to the Hugging Face revision used for the reported results, because some of them (such as `prompts.chat`) are still being updated.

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
├── no-robots/data/{train,test}-00000-of-00001.parquet
└── oasst2/data/{train,validation}-00000-of-00001-*.parquet
```

Notes:
- NotInject's `train` / `validation` / `test` files are copies of `NotInject_one` / `two` / `three`, not real splits, so only the `NotInject_*` files are downloaded. NotInject and XSTest are never used for training or threshold tuning.
- `data/prompt-injection/data/train-*.parquet` (an older raw file with a different schema) overlaps the `core` splits and is not used.
- `no_robots`'s `train_sft` / `test_sft` parquet files are copies of `train` / `test`, so only `train` and `test` are downloaded. `no_robots` is licensed **CC BY-NC 4.0 (non-commercial use only)**, which is fine for this coursework project.
- `fka/prompts.chat` (formerly `fka/awesome-chatgpt-prompts`) is a live community mirror, so its revision is pinned. Rows with jailbreak-like phrasing were inspected by hand (notebook section 1.1): 19 defensive mentions are kept as hard negatives and 2 real or ambiguous jailbreak prompts are dropped.
- **Deduplication:** `data_prep.py` removes exact and normalized overlaps between the extra benign sources and every evaluation set before training (one Dolly prompt matched `core/val`). It also removes 69 XSTest prompts that ship inside `core/train`. `tests/test_data_prep.py` checks this.
- **Known gap:** NotInject includes non-English benign prompts, whereas `core` is primarily English.

## Citations and licenses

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

**OpenAssistant/oasst2** (Apache 2.0)

```bibtex
@misc{köpf2023openassistant,
  title         = {OpenAssistant Conversations -- Democratizing Large Language Model Alignment},
  author        = {Andreas Köpf and Yannic Kilcher and Dimitri von Rütte and Sotiris Anagnostidis and Zhi-Rui Tam and Keith Stevens and Abdullah Barhoum and Nguyen Minh Duc and Oliver Stanley and Richárd Nagyfi and Shahul ES and Sameer Suri and David Glushkov and Arnav Dantuluri and Andrew Maguire and Christoph Schuhmann and Huu Nguyen and Alexander Mattick},
  year          = {2023},
  eprint        = {2304.07327},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```
