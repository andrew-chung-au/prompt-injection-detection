"""Classical models: TF-IDF + logistic regression, and XGBoost.

Both expose `fit(texts, labels)` and `score(texts) -> P(attack)` so they plug into
`eval_utils.evaluate`. Training-data mixes are built by `build_mix`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from data_prep import SEED, Datasets
from detector import HEAD_CHARS, TAIL_CHARS, truncate  # noqa: F401 (re-exported)
from features import lexical_features

# Long prompts (prompts.chat median ~1k chars, max 144k) are cut to head + tail
# before vectorizing: injections usually sit at the start or the end of a prompt,
# and char n-grams over 100k-char texts are slow without adding signal.
# `truncate` lives in detector.py so the torch-free serving code shares it.


def _prep(texts) -> list[str]:
    return [truncate(str(t)) for t in texts]


# ------------------------------------------------------------------ data mixes
@dataclass(frozen=True)
class Mix:
    """Recipe for a training set: base split + extra benign data."""
    name: str
    base: str = "core"                 # "core" or "full"
    dolly: str = "none"                # "none" | "random" | "hard"
    dolly_n: int = 1500
    no_robots_n: int | None = 0        # 0 = none, None = all, int = random sample
    or_bench: bool = False
    prompts_chat: bool = False
    oasst_n: int | None = 0            # short chat turns; 0 = none, None = all, int = random sample


def build_mix(ds: Datasets, pools: dict[str, pd.DataFrame], mix: Mix,
              dolly_scorer=None, seed: int = SEED) -> pd.DataFrame:
    """Assemble the training frame for `mix` from `ds` and the benign fit pools.

    `dolly_scorer` (model with .score) is needed for mix.dolly == "hard": the
    `dolly_n` Dolly prompts it scores as most attack-like are taken
    (hard-negative mining with a core-only model; training data only).
    """
    parts = [ds.train_core if mix.base == "core" else ds.train_full]
    if mix.dolly == "random":
        parts.append(pools["dolly"].sample(mix.dolly_n, random_state=seed))
    elif mix.dolly == "hard":
        if dolly_scorer is None:
            raise ValueError("hard-negative Dolly mining needs dolly_scorer")
        scores = dolly_scorer.score(pools["dolly"]["text"])
        parts.append(pools["dolly"].iloc[np.argsort(-scores)[: mix.dolly_n]])
    if mix.no_robots_n is None:
        parts.append(pools["no_robots"])
    elif mix.no_robots_n > 0:
        parts.append(pools["no_robots"].sample(mix.no_robots_n, random_state=seed))
    if mix.or_bench:
        parts.append(pools["or_bench"])
    if mix.prompts_chat:
        parts.append(pools["prompts_chat"])
    if mix.oasst_n is None:
        parts.append(pools["oasst_short"])
    elif mix.oasst_n > 0:
        parts.append(pools["oasst_short"].sample(mix.oasst_n, random_state=seed))
    cols = ["text", "label", "dataset", "category"]
    return pd.concat([p[cols] for p in parts], ignore_index=True)


# Selected in notebook sections 10.1-10.2; reused by the neural models and train.py.
SELECTED_MIX = Mix("full +benign mix +oasst 5k", base="full", dolly="hard", no_robots_n=2000,
                   or_bench=True, prompts_chat=True, oasst_n=5000)
HARD_MINING_CFG = dict(word_ngrams=(1, 2), char_ngrams=(2, 5), sublinear_tf=False, C=32)


def selected_training_mix(ds: Datasets, pools: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The training set selected in the baseline experiments (notebook section 10.2).

    full + 1.5k hard-mined Dolly + OR-Bench + prompts.chat + 2k no_robots + 5k oasst
    short chat turns, with Dolly mined by the selected core-only TF-IDF + LR (section 10.1).
    """
    miner = TfidfLR(**HARD_MINING_CFG).fit(ds.train_core["text"], ds.train_core["label"])
    return build_mix(ds, pools, SELECTED_MIX, dolly_scorer=miner)


# ------------------------------------------------------- TF-IDF + LogReg model
@dataclass
class TfidfLR:
    """Word (and optionally char) TF-IDF n-grams + L2 logistic regression."""
    word_ngrams: tuple[int, int] = (1, 2)
    char_ngrams: tuple[int, int] | None = (2, 5)   # None = word features only
    sublinear_tf: bool = True
    min_df: int = 2
    max_features: int | None = 200_000             # per vectorizer
    C: float = 4.0                                 # inverse regularization strength
    class_weight: str | None = None
    vecs: list = field(default_factory=list, init=False, repr=False)
    clf: LogisticRegression | None = field(default=None, init=False, repr=False)

    def _vectorizers(self):
        vecs = [TfidfVectorizer(ngram_range=self.word_ngrams, sublinear_tf=self.sublinear_tf,
                                min_df=self.min_df, max_features=self.max_features,
                                strip_accents=None, lowercase=True)]
        if self.char_ngrams:
            vecs.append(TfidfVectorizer(analyzer="char_wb", ngram_range=self.char_ngrams,
                                        sublinear_tf=self.sublinear_tf, min_df=self.min_df,
                                        max_features=self.max_features, lowercase=True))
        return vecs

    def transform(self, texts):
        texts = _prep(texts)
        return hstack([v.transform(texts) for v in self.vecs]).tocsr()

    def fit(self, texts, labels):
        texts = _prep(texts)
        self.vecs = self._vectorizers()
        X = hstack([v.fit_transform(texts) for v in self.vecs]).tocsr()
        # sklearn >= 1.10 deprecates C in favor of alpha = 1 / C
        self.clf = LogisticRegression(alpha=1.0 / self.C, class_weight=self.class_weight,
                                      max_iter=3000)
        self.clf.fit(X, np.asarray(labels))
        return self

    def score(self, texts) -> np.ndarray:
        return self.clf.predict_proba(self.transform(texts))[:, 1]

    def top_weights(self, k: int = 20) -> pd.Series:
        names = np.concatenate([
            [f"{'w' if i == 0 else 'c'}:{n}" for n in v.get_feature_names_out()]
            for i, v in enumerate(self.vecs)
        ])
        w = pd.Series(self.clf.coef_[0], index=names)
        return pd.concat([w.nlargest(k), w.nsmallest(k)]).sort_values()


# ------------------------------------------------------------- XGBoost model
@dataclass
class LexicalXGB:
    """XGBoost over compact features.

    Feature groups (toggle to ablate):
      * lexical:   the regex / ratio features from features.py
      * tfidf_oof: out-of-fold TF-IDF+LR attack score (stacking; OOF on train so
                   the tree never sees in-sample LR scores)
      * svd:       TruncatedSVD components of the word TF-IDF matrix
    """
    use_tfidf_oof: bool = True
    svd_components: int = 0
    params: dict = field(default_factory=dict)
    num_boost_round: int = 400
    n_folds: int = 5
    tfidf_kwargs: dict = field(default_factory=dict)
    seed: int = SEED
    booster: xgb.Booster | None = field(default=None, init=False, repr=False)
    feature_names: list[str] = field(default_factory=list, init=False)

    DEFAULT_PARAMS = dict(objective="binary:logistic", eval_metric="aucpr", max_depth=4,
                          eta=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
                          reg_lambda=1.0, reg_alpha=0.0, tree_method="hist", nthread=8)

    def _features(self, texts, oof_scores=None) -> pd.DataFrame:
        F = lexical_features(texts)
        F["log_chars"] = np.log1p(F.pop("n_chars"))
        if self.use_tfidf_oof:
            F["tfidf_lr_score"] = (oof_scores if oof_scores is not None
                                   else self.tfidf_.score(texts))
        if self.svd_components:
            Z = self.svd_.transform(self.svd_vec_.transform(_prep(texts)))
            for i in range(Z.shape[1]):
                F[f"svd_{i}"] = Z[:, i]
        return F

    def fit(self, texts, labels):
        F = self.prepare(texts, labels)
        return self.fit_booster(F, labels)

    def prepare(self, texts, labels) -> pd.DataFrame:
        """Fit the feature extractors and return the training feature matrix.

        Split from `fit_booster` so hyperparameter search builds features once.
        """
        texts, y = list(texts), np.asarray(labels)
        oof = None
        if self.use_tfidf_oof:
            oof = np.zeros(len(texts))
            skf = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.seed)
            for tr, te in skf.split(texts, y):
                m = TfidfLR(**self.tfidf_kwargs).fit([texts[i] for i in tr], y[tr])
                oof[te] = m.score([texts[i] for i in te])
            self.tfidf_ = TfidfLR(**self.tfidf_kwargs).fit(texts, y)
        if self.svd_components:
            self.svd_vec_ = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2,
                                            max_features=100_000)
            X = self.svd_vec_.fit_transform(_prep(texts))
            self.svd_ = TruncatedSVD(self.svd_components, random_state=self.seed).fit(X)
        F = self._features(texts, oof)
        self.feature_names = list(F.columns)
        return F

    def fit_booster(self, F: pd.DataFrame, labels):
        params = {**self.DEFAULT_PARAMS, **self.params, "seed": self.seed}
        dtrain = xgb.DMatrix(F, label=np.asarray(labels))
        self.booster = xgb.train(params, dtrain, num_boost_round=self.num_boost_round)
        return self

    def features(self, texts) -> pd.DataFrame:
        """Inference-time feature matrix (cache it when scoring the same texts repeatedly)."""
        return self._features(list(texts))

    def score_features(self, F: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(xgb.DMatrix(F))

    def score(self, texts) -> np.ndarray:
        return self.booster.predict(xgb.DMatrix(self._features(list(texts))))

    def gain_importance(self) -> pd.Series:
        g = self.booster.get_score(importance_type="total_gain")
        return pd.Series(g).reindex(self.feature_names).fillna(0).sort_values(ascending=False)

    def shap_values(self, texts) -> pd.DataFrame:
        """Per-prompt SHAP contributions (XGBoost's built-in TreeSHAP); last column = bias."""
        F = self._features(list(texts))
        contrib = self.booster.predict(xgb.DMatrix(F), pred_contribs=True)
        return pd.DataFrame(contrib, columns=self.feature_names + ["bias"])
