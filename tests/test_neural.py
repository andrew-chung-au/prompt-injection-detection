import numpy as np
import pytest

torch = pytest.importorskip("torch")

from neural import EmbeddingMLP, FineTuneConfig  # noqa: E402


def _toy(n=400, d=16, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, d)) + y[:, None] * 1.5
    return X.astype(np.float32), y


@pytest.mark.parametrize("layers", [0, 1, 2])
def test_mlp_learns_and_is_deterministic(layers):
    X, y = _toy()
    Xv, yv = _toy(seed=1)
    a = EmbeddingMLP(hidden_layers=layers, hidden_size=32, max_epochs=10).fit_embeddings(X, y, Xv, yv)
    b = EmbeddingMLP(hidden_layers=layers, hidden_size=32, max_epochs=10).fit_embeddings(X, y, Xv, yv)
    pa, pb = a.score_embeddings(Xv), b.score_embeddings(Xv)
    from sklearn.metrics import average_precision_score
    assert average_precision_score(yv, pa) > 0.9  # early stopping optimizes ranking, not p=0.5 accuracy
    np.testing.assert_allclose(pa, pb, atol=1e-5)


def test_finetune_slug_tracks_config():
    assert FineTuneConfig().slug() == FineTuneConfig().slug()
    assert FineTuneConfig().slug() != FineTuneConfig(lr=5e-5).slug()


def test_head_tail_token_truncation():
    from neural import FineTunedTransformer
    try:
        m = FineTunedTransformer(FineTuneConfig(max_len=32, head_tokens=20))
    except Exception as e:  # offline and not cached
        pytest.skip(f"tokenizer unavailable: {e}")
    ids = m.encode(["word " * 500 + "FINALMARKER", "short prompt"])
    assert len(ids[0]) == 32
    assert "FINALMARKER" in m.tokenizer.decode(ids[0]).replace(" ", "").replace("#", "")
    assert ids[1][0] == m.tokenizer.cls_token_id and ids[1][-1] == m.tokenizer.sep_token_id
