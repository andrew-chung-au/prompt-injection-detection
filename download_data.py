"""Download every dataset into data/ (about 100 MB, public, no login).

    uv run python download_data.py

Each dataset is pinned to the Hugging Face revision used for the reported results,
because some of them (e.g. prompts.chat) are still being updated. Files that are
already in place are not downloaded again. Sources and licenses: docs/data.md.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import snapshot_download

from data_prep import DATA_DIR

# (Hugging Face dataset, revision, folder in data/, files)
DATASETS = [
    ("neuralchemy/Prompt-injection-dataset", "7d70432dfcf47a821612cbf9d34e9d9e3ad20e75", "prompt-injection",
     ["core/*.parquet", "full/*.parquet"]),
    ("leolee99/NotInject", "847ae76cf8fea5ed325429e569ae8cfef022d2e0", "not-inject", ["data/NotInject_*.parquet"]),
    ("databricks/databricks-dolly-15k", "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a", "databricks-dolly-15k",
     ["databricks-dolly-15k.jsonl"]),
    ("bench-llm/or-bench", "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272", "or-bench-hard-1k", ["or-bench-hard-1k.csv"]),
    ("Paul/XSTest", "f600c994b256f12867dfa5b3eb3d545a3e62f8b5", "xstest", ["xstest_prompts.csv"]),
    ("fka/prompts.chat", "bac07e1fb14ece2b309260a7cafbd22ec32b1921", "prompts-chat", ["prompts.csv"]),
    ("HuggingFaceH4/no_robots", "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b", "no-robots",
     ["data/train-*.parquet", "data/test-*.parquet"]),
    ("OpenAssistant/oasst2", "179dd21fc55192153d94adb0e0ce8f69e222bf75", "oasst2", ["data/*.parquet"]),
]


def fetch(dataset: tuple) -> str:
    repo, revision, folder, patterns = dataset
    snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=patterns,
                      local_dir=DATA_DIR / folder)
    return f"ok  data/{folder}  ({repo}@{revision[:7]})"


def main() -> None:
    with ThreadPoolExecutor(max_workers=4) as pool:
        for line in pool.map(fetch, DATASETS):
            print(line)


if __name__ == "__main__":
    main()
