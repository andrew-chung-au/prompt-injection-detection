"""Neural models: an MLP over frozen multilingual sentence embeddings, and a
fine-tuned multilingual DistilBERT.

Both expose `score(texts) -> P(attack)` so they plug into `eval_utils.evaluate`.
They use the GPU when torch sees one and fall back to CPU.

Long prompts are cut to head + tail (injections usually sit at the start or the
end), the same idea as the classical models but measured in tokens here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from data_prep import PROCESSED_DIR, SEED
from detector import head_tail_ids, truncate

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BACKBONE = "distilbert-base-multilingual-cased"
EMBED_CACHE = PROCESSED_DIR / "embeddings"


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------ frozen embeddings + MLP
class Embedder:
    """Multilingual sentence embeddings with an on-disk cache (data/processed/embeddings/)."""

    def __init__(self, model_name: str = EMBED_MODEL, max_seq_length: int = 256,
                 batch_size: int = 64):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=str(device()))
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.cache_dir = EMBED_CACHE / model_name.replace("/", "__")

    @staticmethod
    def _prep(text: str) -> str:
        # ~256 tokens of head + tail; sentence-transformers would keep only the head
        text = str(text)
        return text if len(text) <= 1100 else text[:800] + " … " + text[-300:]

    def encode(self, texts) -> np.ndarray:
        texts = [self._prep(t) for t in texts]
        key = hashlib.sha1("\x1f".join(texts).encode()).hexdigest()[:16]
        path = self.cache_dir / f"{key}.npy"
        if path.exists():
            return np.load(path)
        X = self.model.encode(texts, batch_size=self.batch_size, convert_to_numpy=True,
                              normalize_embeddings=True, show_progress_bar=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, X)
        return X


@dataclass
class EmbeddingMLP:
    """Feed-forward classifier over frozen sentence embeddings.

    Tunable: hidden_layers (0 = logistic regression on embeddings), hidden_size,
    dropout, lr, weight_decay. Early-stops on core/val PR-AUC.
    """
    hidden_layers: int = 1
    hidden_size: int = 256
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    max_epochs: int = 60
    patience: int = 8
    seed: int = SEED
    embedder: Embedder | None = field(default=None, repr=False)
    net: nn.Module | None = field(default=None, init=False, repr=False)
    history: list = field(default_factory=list, init=False, repr=False)

    def _build(self, dim: int) -> nn.Module:
        layers, d = [], dim
        for _ in range(self.hidden_layers):
            layers += [nn.Linear(d, self.hidden_size), nn.ReLU(), nn.Dropout(self.dropout)]
            d = self.hidden_size
        layers.append(nn.Linear(d, 1))
        return nn.Sequential(*layers)

    def fit_embeddings(self, X, y, X_val, y_val):
        set_seed(self.seed)
        dev = device()
        X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        Xv = torch.tensor(X_val, dtype=torch.float32, device=dev)
        self.net = self._build(X.shape[1]).to(dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        g = torch.Generator().manual_seed(self.seed)
        best, best_state, bad = -1.0, None, 0
        self.history = []
        for epoch in range(self.max_epochs):
            self.net.train()
            for idx in torch.randperm(len(X), generator=g).split(self.batch_size):
                opt.zero_grad()
                loss = loss_fn(self.net(X[idx].to(dev)).squeeze(1), y[idx].to(dev))
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                pv = torch.sigmoid(self.net(Xv).squeeze(1)).cpu().numpy()
            ap = average_precision_score(y_val, pv)
            self.history.append(ap)
            if ap > best + 1e-4:
                best, best_state, bad = ap, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.best_epoch = int(np.argmax(self.history)) + 1
        return self

    def score_embeddings(self, X) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            Xt = torch.tensor(X, dtype=torch.float32, device=device())
            return torch.sigmoid(self.net(Xt).squeeze(1)).cpu().numpy()

    def score(self, texts) -> np.ndarray:
        return self.score_embeddings(self.embedder.encode(texts))


# ------------------------------------------------- fine-tuned DistilBERT model
@dataclass
class FineTuneConfig:
    model_name: str = BACKBONE
    max_len: int = 256
    head_tokens: int = 192          # rest of the budget goes to the tail
    lr: float = 3e-5
    epochs: int = 3
    batch_size: int = 16
    grad_accum: int = 2             # effective batch = batch_size * grad_accum
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    freeze_embeddings: bool = True  # keep multilingual token embeddings intact (+ saves GPU memory)
    seed: int = SEED

    def slug(self) -> str:
        h = hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:8]
        return f"{self.model_name.split('/')[-1]}-L{self.max_len}-lr{self.lr:g}-{h}"


def checkpoint_path(cfg: FineTuneConfig, texts, labels, models_dir: Path = Path("models")) -> Path:
    """models/<config slug>-data<hash of the training texts + labels>."""
    data_key = hashlib.sha1("\x1f".join(map(str, texts)).encode()
                            + np.asarray(labels).tobytes()).hexdigest()[:8]
    return Path(models_dir) / f"{cfg.slug()}-data{data_key}"


class FineTunedTransformer:
    """Sequence classifier fine-tuned end to end; early-stops on core/val PR-AUC."""

    def __init__(self, cfg: FineTuneConfig | None = None):
        from transformers import AutoTokenizer
        self.cfg = cfg or FineTuneConfig()
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_name)
        self.model = None
        self.history: list[dict] = []

    # -- tokenization: head + tail token truncation
    def encode(self, texts) -> list[list[int]]:
        tok, cfg = self.tokenizer, self.cfg
        ids = tok([truncate(str(t)) for t in texts], add_special_tokens=False,
                  truncation=False, verbose=False)["input_ids"]
        return [head_tail_ids(x, cfg.max_len, cfg.head_tokens, tok.cls_token_id, tok.sep_token_id) for x in ids]

    def _batches(self, ids, order, batch_size):
        pad = self.tokenizer.pad_token_id
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            width = max(len(ids[i]) for i in idx)
            inp = torch.full((len(idx), width), pad, dtype=torch.long)
            att = torch.zeros((len(idx), width), dtype=torch.long)
            for r, i in enumerate(idx):
                inp[r, : len(ids[i])] = torch.tensor(ids[i])
                att[r, : len(ids[i])] = 1
            yield idx, inp, att

    def _device(self) -> torch.device:
        return next(self.model.parameters()).device     # wherever the model lives (GPU, or CPU for benchmarks)

    def _autocast(self):
        dev = self._device()
        if dev.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            return torch.autocast("cuda", dtype=dtype)
        return torch.autocast("cpu", enabled=False)

    @torch.no_grad()
    def _predict_ids(self, ids, batch_size: int = 64) -> np.ndarray:
        self.model.eval()
        dev = self._device()
        order = np.argsort([len(x) for x in ids])        # length-sorted = less padding
        out = np.zeros(len(ids))
        for idx, inp, att in self._batches(ids, order, batch_size):
            with self._autocast():
                logits = self.model(input_ids=inp.to(dev), attention_mask=att.to(dev)).logits
            out[idx] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        return out

    def fit(self, texts, labels, val_texts, val_labels, log=print):
        from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
        cfg, dev = self.cfg, device()
        set_seed(cfg.seed)
        self.model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, num_labels=2).to(dev)
        if cfg.freeze_embeddings:
            for p in self.model.base_model.embeddings.parameters():
                p.requires_grad = False
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        steps = int(np.ceil(len(texts) / (cfg.batch_size * cfg.grad_accum))) * cfg.epochs
        sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * steps), steps)
        use_scaler = dev.type == "cuda" and not torch.cuda.is_bf16_supported()
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        ids, y = self.encode(texts), torch.tensor(np.asarray(labels), dtype=torch.long)
        val_ids, yv = self.encode(val_texts), np.asarray(val_labels)
        rng = np.random.default_rng(cfg.seed)
        best, best_state = -1.0, None
        self.history = []
        for epoch in range(1, cfg.epochs + 1):
            self.model.train()
            t0, total = time.perf_counter(), 0.0
            # bucket by length within shuffled chunks: random order, little padding
            order = rng.permutation(len(ids))
            chunks = [order[i:i + cfg.batch_size * 50] for i in range(0, len(order), cfg.batch_size * 50)]
            order = np.concatenate([c[np.argsort([len(ids[j]) for j in c])] for c in chunks])
            batches = list(self._batches(ids, order, cfg.batch_size))
            rng.shuffle(batches)
            opt.zero_grad()
            for step, (idx, inp, att) in enumerate(batches, 1):
                with self._autocast():
                    out = self.model(input_ids=inp.to(dev), attention_mask=att.to(dev),
                                     labels=y[idx].to(dev))
                scaler.scale(out.loss / cfg.grad_accum).backward()
                total += out.loss.item()
                if step % cfg.grad_accum == 0 or step == len(batches):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad()
                    sched.step()
            pv = self._predict_ids(val_ids)
            ap = average_precision_score(yv, pv)
            rec = {"epoch": epoch, "train_loss": total / len(batches), "val_pr_auc": ap,
                   "seconds": time.perf_counter() - t0}
            self.history.append(rec)
            log(f"epoch {epoch}: loss {rec['train_loss']:.4f}  val PR-AUC {ap:.4f}  ({rec['seconds']:.0f}s)")
            if ap > best:
                best = ap
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(best_state)
        self.best_epoch = int(np.argmax([h["val_pr_auc"] for h in self.history])) + 1
        return self

    def score(self, texts) -> np.ndarray:
        return self._predict_ids(self.encode(texts))

    # -- persistence (models/ is gitignored)
    def save(self, path: Path) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / "finetune_config.json").write_text(json.dumps(
            {"config": asdict(self.cfg), "history": self.history, "best_epoch": self.best_epoch}, indent=2))
        return path

    @classmethod
    def load(cls, path: Path, device_name: str | None = None) -> "FineTunedTransformer":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        path = Path(path)
        meta = json.loads((path / "finetune_config.json").read_text())
        obj = cls.__new__(cls)
        obj.cfg = FineTuneConfig(**meta["config"])
        obj.tokenizer = AutoTokenizer.from_pretrained(path)
        obj.model = AutoModelForSequenceClassification.from_pretrained(path).to(device_name or device())
        obj.history, obj.best_epoch = meta["history"], meta["best_epoch"]
        return obj

    @classmethod
    def fit_or_load(cls, cfg: FineTuneConfig, texts, labels, val_texts, val_labels,
                    models_dir: Path = Path("models"), log=print) -> "FineTunedTransformer":
        """Reuse a saved checkpoint for this exact config + training data, otherwise train and save."""
        path = checkpoint_path(cfg, texts, labels, models_dir)
        if (path / "finetune_config.json").exists():
            log(f"loading cached checkpoint {path}")
            return cls.load(path)
        m = cls(cfg).fit(texts, labels, val_texts, val_labels, log=log)
        m.save(path)
        return m
