"""Classification metrics, and the prior-correction knob.

Prior correction (post-hoc logit adjustment, Menon et al. ICLR 2021).
The balanced class x hour sampler shows the classifier every class equally
often, so its softmax estimates the *balanced* posterior -- p(y|x) under a
uniform prior.  Real traffic is not balanced (CESNET: 26.6% "Other services"
vs 0.2% Videoconferencing).  Bayes' rule says the natural-distribution
posterior is the balanced one times the prior, i.e. in logit space:

    logits_natural = logits_balanced + log(prior)

`prior_correction(logits, log_prior, tau)` applies tau * log(prior):
    tau = 0   keep the balanced decision rule -> best macro-F1 / rare classes
    tau = 1   Bayes-correct for the natural distribution -> best accuracy
and anything in between is a point on the trade-off curve.  Why this over
class-weighted loss: reweighting changes gradient magnitudes during training
(and the earlier measurement of it was inside noise, docs/adr/0008); this is
one line at inference, needs no retraining, and tau is chosen on validation
for whichever metric the deployment actually cares about.
"""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    x = logits / T
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def accuracy(y, pred) -> float:
    return float(np.mean(np.asarray(y) == np.asarray(pred)))


def macro_f1(y, pred, n_classes: int | None = None) -> float:
    """Mean F1 over classes present in y.  One bincount, so it is cheap enough
    to call inside a 1000-resample bootstrap on 240k flows."""
    y, pred = np.asarray(y, dtype=np.int64), np.asarray(pred, dtype=np.int64)
    C = int(max(y.max(), pred.max())) + 1 if n_classes is None else n_classes
    cm = np.bincount(y * C + pred, minlength=C * C).reshape(C, C)
    tp, support, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    f1 = 2 * tp / np.maximum(support + predicted, 1)   # = 2tp / (2tp + fp + fn)
    return float(f1[support > 0].mean())


def per_class(y, pred, classes: list[str]) -> dict:
    out = {}
    for i, c in enumerate(classes):
        m = y == i
        if m.any():
            out[c] = {"n": int(m.sum()), "recall": float(np.mean(pred[m] == i)),
                      "precision": float(np.mean(y[pred == i] == i)) if (pred == i).any() else 0.0}
    return out


def confusion(y, pred, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    return cm


def log_prior(counts: np.ndarray) -> np.ndarray:
    p = np.asarray(counts, dtype=np.float64) + 1.0
    return np.log(p / p.sum())


def prior_correction(logits: np.ndarray, log_prior_: np.ndarray, tau: float) -> np.ndarray:
    return logits + tau * log_prior_[None, :]


def tau_sweep(logits, y, log_prior_, taus=np.linspace(-1.0, 1.5, 26)):
    """Accuracy and macro-F1 along the prior-correction path.  Negative tau is
    how a model trained on the NATURAL distribution moves toward macro-F1."""
    rows = []
    for t in taus:
        pred = prior_correction(logits, log_prior_, t).argmax(1)
        rows.append({"tau": float(t), "acc": accuracy(y, pred), "macro_f1": macro_f1(y, pred)})
    return rows


def best_tau(rows, metric: str = "acc") -> float:
    return max(rows, key=lambda r: r[metric])["tau"]


def knn_predict(z_bank, y_bank, z_query, k: int = 5, n_classes: int | None = None,
                batch: int = 4096) -> np.ndarray:
    """Cosine k-NN with similarity-weighted votes (embeddings are unit-norm)."""
    n_classes = n_classes or int(y_bank.max()) + 1
    out = np.empty(z_query.shape[0], dtype=np.int64)
    for a in range(0, z_query.shape[0], batch):
        s = z_query[a:a + batch] @ z_bank.T
        top = np.argpartition(-s, k, axis=1)[:, :k]
        w = np.take_along_axis(s, top, 1)
        votes = np.zeros((s.shape[0], n_classes))
        np.add.at(votes, (np.arange(s.shape[0])[:, None], y_bank[top]), np.maximum(w, 0) + 1e-6)
        out[a:a + batch] = votes.argmax(1)
    return out
