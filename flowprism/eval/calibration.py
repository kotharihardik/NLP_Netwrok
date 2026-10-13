"""Calibration: does "90% confident" mean right 90% of the time?

It matters here because confidence is *acted on*: the streaming server
early-exits when the top probability clears a threshold, and the QoS rule
promotes a flow based on the prediction set.  An over-confident model exits
early on flows it gets wrong.

Temperature scaling (Guo et al. 2017) divides every logit by one scalar T fit
on validation data by minimising NLL.  One parameter, so it cannot overfit
and it cannot change the argmax -- accuracy is untouched, only confidence is
re-scaled.  ECE (expected calibration error) is the bin-weighted gap between
confidence and accuracy, reported before and after.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from .metrics import softmax


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(np.float64)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def reliability(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    conf, pred = probs.max(1), probs.argmax(1)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return [{"bin": b / n_bins, "n": int((bins == b).sum()),
             "confidence": float(conf[bins == b].mean()),
             "accuracy": float((pred[bins == b] == y[bins == b]).mean())}
            for b in range(n_bins) if (bins == b).any()]


def nll(logits: np.ndarray, y: np.ndarray, T: float) -> float:
    p = softmax(logits, T)
    return float(-np.mean(np.log(p[np.arange(y.size), y] + 1e-12)))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    r = minimize_scalar(lambda lt: nll(logits, y, float(np.exp(lt))),
                        bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(r.x))
