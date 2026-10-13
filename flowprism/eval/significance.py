"""Is a difference between two models real?  Bootstrap intervals and McNemar.

The earlier ablation table (ADR 0014) called a +0.39-point gain "inside noise"
without ever measuring the noise.  This module measures it.

  bootstrap_ci      percentile interval of a metric over resampled test sets.
                    Covers *test-set sampling* noise only -- not seed-to-seed
                    training variance, which needs repeated training runs.
  paired_bootstrap  interval of (metric_A - metric_B) where both models are
                    scored on the SAME resampled flows each time.  Pairing
                    cancels the shared difficulty of the test set, so it is
                    far tighter than comparing two separate intervals.
  mcnemar           exact test on the discordant pairs: flows A got right and
                    B got wrong (b) vs the reverse (c).  Flows both got right or
                    both got wrong carry no information about which is better.
                    Under H0, b ~ Binomial(b + c, 0.5).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

from .metrics import accuracy, macro_f1


def _metric(name):
    return {"acc": accuracy, "macro_f1": macro_f1}[name]


def bootstrap_ci(y, pred, metric: str = "acc", n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 0) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    f = _metric(metric)
    rng = np.random.default_rng(seed)
    vals = np.array([f(y[i], pred[i]) for i in
                     (rng.integers(0, y.size, y.size) for _ in range(n_boot))])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"value": f(y, pred), "lo": float(lo), "hi": float(hi)}


def paired_bootstrap(y, pred_a, pred_b, metric: str = "acc", n_boot: int = 1000,
                     alpha: float = 0.05, seed: int = 0) -> dict:
    y, pa, pb = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    f = _metric(metric)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, y.size, y.size)
        diffs.append(f(y[i], pa[i]) - f(y[i], pb[i]))
    diffs = np.asarray(diffs)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": f(y, pa) - f(y, pb), "lo": float(lo), "hi": float(hi),
            "significant": bool(lo > 0 or hi < 0)}


def mcnemar(y, pred_a, pred_b) -> dict:
    y = np.asarray(y)
    ca, cb = np.asarray(pred_a) == y, np.asarray(pred_b) == y
    b, c = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    return {"a_only": b, "b_only": c, "p_value": p}
