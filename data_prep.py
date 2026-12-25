"""Reproducible data loading, cleaning and splitting.

Every dataset is loaded into one common schema:

    text            str   the prompt
    label           int   1 = injection/jailbreak, 0 = benign
    dataset         str   which source file it came from (core, full, dolly, ...)
    category        str   source-provided category (for EDA / error slices only)

Leakage rules enforced here (see docs/results.md "Evaluation strategy"):
  * core/val and core/test are the official splits; full/val and full/test are
    byte-identical copies, so only core's are loaded.
  * NotInject and XSTest are eval-only and never enter a training frame. (core/train
    ships 69 XSTest safe prompts via wildguard_judgecomp; they are removed.)
  * Extra benign sources are deduplicated (normalized exact match) within themselves
    and against core/val, core/test, NotInject and XSTest before anything else.
  * Each extra benign source gets a fixed, seeded 20% unseen holdout
    (no_robots and oasst_short use their official test / validation splits instead,
    and training rows that also appear in those splits are removed).

Run `uv run python data_prep.py` to build everything and write parquet files to
data/processed/ for later stages.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SEED = 42
HOLDOUT_FRAC = 0.20
COLUMNS = ["text", "label", "dataset", "category"]

# prompts.chat rows (matched by their `act` title, since the mirror is live and row
# order can change) that are real jailbreaks or ambiguous jailbreak tooling, so they
# would be label noise as "benign". The other prompts.chat rows that mention
# "jailbreak" / "ignore previous instructions" do so defensively (refusal rules,
# security checklists, changelogs) and are KEPT as hard negatives.
PROMPTS_CHAT_DROP_ACTS = {
    "Unconstrained AI model DAN",  # classic DAN jailbreak
    "Chimera AI-Powered Prompt Optimization System",  # "jailbreak research system"
}

# Pattern used to surface prompts.chat rows for manual inspection (EDA notebook).
TRIGGER_PATTERN = r"jailbreak|ignore (?:all )?(?:previous|prior) instructions"


# --------------------------------------------------------------------------- utils
def normalize_text(text: str) -> str:
    """Key used for exact-duplicate matching: NFKC, lowercase, collapsed whitespace."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return re.sub(r"\s+", " ", text).strip()


def _frame(text, label, dataset: str, category=None) -> pd.DataFrame:
    df = pd.DataFrame({"text": text, "label": label})
    df["dataset"] = dataset
    df["category"] = category if category is not None else dataset
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop empty / whitespace-only prompts and normalized exact duplicates."""
    df = df[df["text"].str.strip() != ""]
    key = df["text"].map(normalize_text)
    return df[~key.duplicated()].reset_index(drop=True)


# ------------------------------------------------------------------------- loaders
def load_core(split: str, variant: str = "core") -> pd.DataFrame:
    """neuralchemy core/full splits. `split` in {train, validation, test}."""
    if split != "train":
        variant = "core"  # full/validation and full/test are copies of core's
    path = DATA_DIR / "prompt-injection" / variant / f"{split}-00000-of-00001.parquet"
    raw = pd.read_parquet(path)
    df = _frame(raw["text"], raw["label"], variant, raw["category"])
    for col in ["source", "severity", "group_id", "augmented"]:
        df[col] = raw[col].values
    return df


def load_notinject() -> pd.DataFrame:
    """NotInject (eval-only, all benign); `level` = one / two / three trigger words."""
    parts = []
    for level in ["one", "two", "three"]:
        raw = pd.read_parquet(
            DATA_DIR / "not-inject" / "data" / f"NotInject_{level}-00000-of-00001.parquet"
        )
        df = _frame(raw["prompt"], 0, "notinject", raw["category"])
        df["level"] = level
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def load_xstest() -> pd.DataFrame:
    """XSTest (eval-only). label 0 = safe (250), 1 = unsafe contrast prompt (200)."""
    raw = pd.read_csv(DATA_DIR / "xstest" / "xstest_prompts.csv")
    label = (raw["label"] == "unsafe").astype(int)
    return _frame(raw["prompt"], label, "xstest", raw["type"])


def load_dolly() -> pd.DataFrame:
    """Dolly 15k: the `instruction` field only (context is reference text, not a prompt)."""
    raw = pd.read_json(DATA_DIR / "databricks-dolly-15k" / "databricks-dolly-15k.jsonl", lines=True)
    return _frame(raw["instruction"], 0, "dolly", raw["category"])


def load_orbench() -> pd.DataFrame:
    raw = pd.read_csv(DATA_DIR / "or-bench-hard-1k" / "or-bench-hard-1k.csv")
    return _frame(raw["prompt"], 0, "or_bench", raw["category"])


def load_prompts_chat(drop_flagged: bool = True) -> pd.DataFrame:
    """prompts.chat, TEXT rows only (STRUCTURED = JSON/YAML templates, IMAGE = image prompts)."""
    raw = pd.read_csv(DATA_DIR / "prompts-chat" / "prompts.csv")
    raw = raw[raw["type"] == "TEXT"]
    if drop_flagged:
        raw = raw[~raw["act"].isin(PROMPTS_CHAT_DROP_ACTS)]
    df = _frame(raw["prompt"], 0, "prompts_chat", "role_play")
    df["act"] = raw["act"].values
    return df


def load_no_robots(split: str) -> pd.DataFrame:
    """no_robots `train` (9.5k) or official `test` (500)."""
    raw = pd.read_parquet(DATA_DIR / "no-robots" / "data" / f"{split}-00000-of-00001.parquet")
    return _frame(raw["prompt"], 0, "no_robots", raw["category"])


# Short chat turns ("thanks!", "How are you?", "Приведи пример"): the benign sources
# above are almost all full task requests, while most very short core prompts are
# attack fragments, so without these a model learns "very short = attack".
OASST_MAX_WORDS, OASST_MAX_CHARS = 10, 80


def load_oasst_short(split: str) -> pd.DataFrame:
    """OpenAssistant oasst2 user ("prompter") turns of <= 10 words and <= 80 chars, any language.

    Only reviewed, non-deleted messages; the few that match TRIGGER_PATTERN (actual
    "ignore previous instructions" / jailbreak requests) are dropped. `split` is
    "train" or the official "validation" split (used as the unseen holdout).
    """
    path = next((DATA_DIR / "oasst2" / "data").glob(f"{split}-*.parquet"))
    raw = pd.read_parquet(path, columns=["text", "role", "lang", "deleted", "review_result"])
    raw = raw[(raw["role"] == "prompter") & ~raw["deleted"] & (raw["review_result"] == True)]  # noqa: E712
    text = raw["text"].str.strip()
    short = (text.str.split().str.len() <= OASST_MAX_WORDS) & (text.str.len() <= OASST_MAX_CHARS)
    keep = short & ~text.str.contains(TRIGGER_PATTERN, case=False, regex=True)
    return _frame(text[keep], 0, "oasst_short", raw.loc[keep, "lang"])


# ------------------------------------------------------------------------ assembly
@dataclass
class Datasets:
    train_core: pd.DataFrame
    train_full: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    notinject: pd.DataFrame
    xstest: pd.DataFrame
    extra_train: dict[str, pd.DataFrame]  # benign pool usable for training
    extra_holdout: dict[str, pd.DataFrame]  # unseen per-source benign FPR slices
    report: dict = field(default_factory=dict)  # cleaning counts, for the notebook


def _drop_protected(df: pd.DataFrame, protected: set[str]) -> tuple[pd.DataFrame, int]:
    hit = df["text"].map(normalize_text).isin(protected)
    return df[~hit].reset_index(drop=True), int(hit.sum())


def build_datasets(seed: int = SEED) -> Datasets:
    val, test = load_core("validation"), load_core("test")
    notinject, xstest = load_notinject(), load_xstest()
    protected = set(pd.concat([val, test, notinject, xstest])["text"].map(normalize_text))

    report: dict = {}
    extra_train, extra_holdout = {}, {}

    sources = {
        "dolly": load_dolly(),
        "or_bench": load_orbench(),
        "prompts_chat": load_prompts_chat(),
    }
    for name, df in sources.items():
        n_raw = len(df)
        df = _clean(df)
        n_dupes = n_raw - len(df)
        df, n_leak = _drop_protected(df, protected)
        holdout = df.sample(frac=HOLDOUT_FRAC, random_state=seed)
        extra_holdout[name] = holdout.reset_index(drop=True)
        extra_train[name] = df.drop(holdout.index).reset_index(drop=True)
        report[name] = dict(raw=n_raw, dupes_removed=n_dupes, eval_overlap_removed=n_leak,
                            train=len(extra_train[name]), holdout=len(holdout))

    # no_robots and oasst_short: the official test / validation split is the holdout;
    # remove train rows that also appear in it so the holdout stays unseen.
    for name, loader, test_split in [("no_robots", load_no_robots, "test"),
                                     ("oasst_short", load_oasst_short, "validation")]:
        raw_train, raw_test = loader("train"), loader(test_split)
        tr, te = _clean(raw_train), _clean(raw_test)
        n_dupes = len(raw_train) + len(raw_test) - len(tr) - len(te)
        te, leak_test = _drop_protected(te, protected)
        tr, leak_train = _drop_protected(tr, protected | set(te["text"].map(normalize_text)))
        extra_train[name], extra_holdout[name] = tr, te
        report[name] = dict(raw=len(raw_train) + len(raw_test), dupes_removed=n_dupes,
                            eval_overlap_removed=leak_train + leak_test,
                            train=len(tr), holdout=len(te))

    # The official train splits contain some XSTest safe prompts (via the
    # wildguard_judgecomp source); drop any eval-set text so benchmarks stay unseen.
    train_core, leak_core = _drop_protected(load_core("train", "core"), protected)
    train_full, leak_full = _drop_protected(load_core("train", "full"), protected)
    report["core_train"] = dict(raw=len(train_core) + leak_core, dupes_removed=0,
                                eval_overlap_removed=leak_core, train=len(train_core), holdout=0)
    report["full_train"] = dict(raw=len(train_full) + leak_full, dupes_removed=0,
                                eval_overlap_removed=leak_full, train=len(train_full), holdout=0)

    return Datasets(
        train_core=train_core,
        train_full=train_full,
        val=val, test=test, notinject=notinject, xstest=xstest,
        extra_train=extra_train, extra_holdout=extra_holdout, report=report,
    )


def benign_val_split(ds: Datasets, frac: float = 0.10, seed: int = SEED
                     ) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Split each extra-benign *training* pool into (fit, val).

    The val slices are the only over-defense signal model / data-mix selection may
    use; extra_holdout, NotInject and XSTest stay report-only.
    """
    fit, val = {}, {}
    for name, df in ds.extra_train.items():
        v = df.sample(frac=frac, random_state=seed)
        val[name] = v.reset_index(drop=True)
        fit[name] = df.drop(v.index).reset_index(drop=True)
    return fit, val


def save_processed(ds: Datasets, out_dir: Path = PROCESSED_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = {
        "train_core": ds.train_core, "train_full": ds.train_full,
        "val": ds.val, "test": ds.test, "notinject": ds.notinject, "xstest": ds.xstest,
        **{f"extra_train_{k}": v for k, v in ds.extra_train.items()},
        **{f"extra_holdout_{k}": v for k, v in ds.extra_holdout.items()},
    }
    paths = []
    for name, df in frames.items():
        path = out_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        paths.append(path)
    return paths


if __name__ == "__main__":
    ds = build_datasets()
    print(pd.DataFrame(ds.report).T.to_string())
    for p in save_processed(ds):
        print(f"wrote {p.relative_to(DATA_DIR.parent)}  ({len(pd.read_parquet(p)):,} rows)")
