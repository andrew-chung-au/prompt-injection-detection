import numpy as np
import pandas as pd
import pytest

import data_prep
from baselines import Mix, build_mix, truncate
from eval_utils import calibrate_threshold, fpr


def test_calibrate_threshold_hits_target_recall():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(200), np.zeros(200)]
    s = np.r_[rng.uniform(0.3, 1, 200), rng.uniform(0, 0.7, 200)]
    for target in [0.9, 0.95, 0.99, 1.0]:
        thr = calibrate_threshold(y, s, target)
        assert (s[y == 1] >= thr).mean() >= target
        # highest such threshold: any higher threshold would drop below target
        higher = np.sort(s[y == 1])[np.sort(s[y == 1]) > thr]
        if len(higher):
            assert (s[y == 1] >= higher[0]).mean() < target


def test_fpr():
    assert fpr([0.1, 0.6, 0.9, 0.4], 0.5) == 0.5


def test_truncate_keeps_head_and_tail():
    t = "A" * 5000 + "TAIL"
    out = truncate(t)
    assert out.startswith("A" * 100) and out.endswith("TAIL") and len(out) < len(t)
    assert truncate("short") == "short"


@pytest.fixture(scope="module")
def ds():
    if not (data_prep.DATA_DIR / "prompt-injection").exists():
        pytest.skip("datasets not downloaded (run download_data.py)")
    return data_prep.build_datasets()


def test_benign_val_split_is_disjoint_and_unseen(ds):
    fit, val = data_prep.benign_val_split(ds)
    key = lambda df: set(df["text"].map(data_prep.normalize_text))
    for src in fit:
        assert not key(fit[src]) & key(val[src])
        assert not key(val[src]) & key(ds.extra_holdout[src])
        assert len(fit[src]) + len(val[src]) == len(ds.extra_train[src])


def test_build_mix_composition(ds):
    fit, val = data_prep.benign_val_split(ds)
    mix = build_mix(ds, fit, Mix("m", dolly="random", dolly_n=100, no_robots_n=50, or_bench=True))
    counts = mix["dataset"].value_counts()
    assert counts["dolly"] == 100 and counts["no_robots"] == 50
    assert counts["or_bench"] == len(fit["or_bench"])
    assert (mix.loc[mix["dataset"] != "core", "label"] == 0).all()
    # validation slices never leak into a training mix
    assert not set(mix["text"]) & set(pd.concat(val.values())["text"])


def test_hard_mining_requires_scorer(ds):
    fit, _ = data_prep.benign_val_split(ds)
    with pytest.raises(ValueError):
        build_mix(ds, fit, Mix("m", dolly="hard"))
