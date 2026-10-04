"""Open-set recognition: can the model say "I have never seen this"?

A closed-set classifier forced to label a new application puts it in the
nearest known class with high confidence.  For traffic that is a real
failure: a new game misfiled as "Social" gets no priority.  Held-out classes
(never trained on, not even in validation) are the unknowns.

Scorers, all higher = more "known", compared rather than assumed:
  msp        max softmax probability (Hendrycks & Gimpel 2017) -- the baseline
  energy     logsumexp of the logits (Liu et al. 2020).  Uses the logit
             *magnitudes* that softmax normalises away; a flow unlike anything
             in training tends to produce small logits everywhere.
  max_cos    cosine to the nearest class prototype in embedding space
  knn        mean cosine to the k nearest training embeddings -- no class
             structure assumed at all
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from .metrics import softmax


def score_msp(logits, T=1.0):
    return softmax(logits, T).max(1)


def score_energy(logits, T=1.0):
    x = logits / T
    m = x.max(1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(1, keepdims=True)))[:, 0] * T


def score_max_cos(z, protos):
    return (z @ protos.T).max(1)


def score_knn(z, z_bank, k=10, batch=4096):
    out = np.empty(z.shape[0])
    for a in range(0, z.shape[0], batch):
        s = z[a:a + batch] @ z_bank.T
        out[a:a + batch] = np.partition(s, -k, axis=1)[:, -k:].mean(1)
    return out


def openset_report(known_scores: np.ndarray, novel_scores: np.ndarray) -> dict:
    """AUROC (novel = positive) and the fraction of novel flows accepted as
    known at the threshold that keeps 95% of known flows (FPR@95TPR)."""
    y = np.r_[np.zeros(known_scores.size), np.ones(novel_scores.size)]
    auroc = float(roc_auc_score(y, -np.r_[known_scores, novel_scores]))
    thr = np.quantile(known_scores, 0.05)
    return {"auroc": auroc, "fpr_at_95tpr": float((novel_scores >= thr).mean()),
            "n_known": int(known_scores.size), "n_novel": int(novel_scores.size)}
