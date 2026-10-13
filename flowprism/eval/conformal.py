"""Split conformal prediction: prediction SETS with a coverage guarantee.

A classifier's argmax is a single guess; a probability is a promise nobody
checks.  Split conformal prediction turns any trained classifier into one
that outputs a set of labels C(x) with

    P( true label in C(x) ) >= 1 - alpha

guaranteed in finite samples, with no assumption on the model -- only that
calibration and test flows are exchangeable.  Procedure: score how "strange"
each labelled validation flow's true label looks, take the (1-alpha) quantile
of those scores, and at test time include every label that looks no stranger.

Three scores:
  LAC   1 - p(true label)                       smallest average sets
  APS   mass ranked above y + u * p(y), u~U(0,1)  adapts set size to difficulty
        (randomised, Romano et al. 2020 -- exact coverage in expectation)
  class-conditional LAC (Mondrian)  one quantile per class -> the guarantee
        holds for EACH class, not just on average.  Matters here: marginal
        coverage can be met while the rare Videoconferencing class -- the one
        a QoS system most needs to get right -- is badly under-covered.

The honest caveat, and a measurement in its own right: exchangeability does
NOT hold under a temporal split.  Test traffic comes later than calibration
traffic, so the realised test coverage minus (1 - alpha) is a direct readout
of distribution drift over the capture window.

`qos_rule` is the operational use.  A flow is promoted to the priority band
only if its prediction set is non-empty and EVERY label in it is
latency-sensitive -- so "promote" means "all plausible explanations of this
flow need low latency", not "the single best guess does".
"""
from __future__ import annotations

import numpy as np


def _quantile(scores: np.ndarray, alpha: float) -> float:
    n = scores.size
    if n == 0:
        return np.inf
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def lac_calibrate(probs, y, alpha=0.1) -> float:
    return _quantile(1.0 - probs[np.arange(y.size), y], alpha)


def lac_sets(probs, qhat) -> np.ndarray:
    return probs >= 1.0 - qhat


def mondrian_calibrate(probs, y, alpha=0.1) -> np.ndarray:
    C = probs.shape[1]
    s = 1.0 - probs[np.arange(y.size), y]
    return np.array([_quantile(s[y == c], alpha) for c in range(C)])


def mondrian_sets(probs, qhats) -> np.ndarray:
    return probs >= 1.0 - qhats[None, :]


def _aps_all_scores(probs, u):
    """Randomised APS score of EVERY label: mass ranked strictly above it plus
    u * its own probability.  Without the u term (always counting the label's
    full mass) APS over-covers -- a test caught 96% realised coverage at a 90%
    target -- because a discrete score cannot hit the quantile exactly."""
    order = np.argsort(-probs, axis=1)
    sp = np.take_along_axis(probs, order, 1)
    before = np.cumsum(sp, axis=1) - sp
    score_sorted = before + u[:, None] * sp
    scores = np.empty_like(probs)
    np.put_along_axis(scores, order, score_sorted, axis=1)
    return scores


def aps_calibrate(probs, y, alpha=0.1, seed=0) -> float:
    u = np.random.default_rng(seed).random(y.size)
    return _quantile(_aps_all_scores(probs, u)[np.arange(y.size), y], alpha)


def aps_sets(probs, qhat, seed=1) -> np.ndarray:
    u = np.random.default_rng(seed).random(probs.shape[0])
    return _aps_all_scores(probs, u) <= qhat


def evaluate_sets(sets: np.ndarray, y: np.ndarray, classes: list[str] | None = None) -> dict:
    covered = sets[np.arange(y.size), y]
    size = sets.sum(1)
    per_class = {}
    for c in np.unique(y):
        name = classes[c] if classes else str(c)
        per_class[name] = float(covered[y == c].mean())
    return {"coverage": float(covered.mean()), "mean_size": float(size.mean()),
            "singleton_rate": float((size == 1).mean()), "empty_rate": float((size == 0).mean()),
            "worst_class_coverage": float(min(per_class.values())), "per_class": per_class}


def qos_rule(sets: np.ndarray, y: np.ndarray, priority: np.ndarray) -> dict:
    """priority: bool per class.  Promote iff the set is non-empty and inside it."""
    nonempty = sets.any(1)
    inside = ~(sets & ~priority[None, :]).any(1)
    promote = nonempty & inside
    truly = priority[y]
    return {"promoted_frac": float(promote.mean()),
            "precision": float(truly[promote].mean()) if promote.any() else 0.0,
            "recall": float(promote[truly].mean()) if truly.any() else 0.0,
            "wrongly_promoted_per_1000": float((promote & ~truly).mean() * 1000)}


def argmax_qos_rule(probs: np.ndarray, y: np.ndarray, priority: np.ndarray,
                    threshold: float = 0.0) -> dict:
    """The baseline rule: promote if the top class is latency-sensitive (and confident)."""
    promote = priority[probs.argmax(1)] & (probs.max(1) >= threshold)
    truly = priority[y]
    return {"promoted_frac": float(promote.mean()),
            "precision": float(truly[promote].mean()) if promote.any() else 0.0,
            "recall": float(promote[truly].mean()) if truly.any() else 0.0,
            "wrongly_promoted_per_1000": float((promote & ~truly).mean() * 1000)}
