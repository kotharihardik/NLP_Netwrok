"""Controlled experiments on REAL flows: perturbations and counterfactuals.

The project's thesis is that the network path rewrites the timing signal a
classifier depends on.  No public capture labels the RTT/jitter/loss it was
recorded under, so a controlled test needs conditions you *set*.  The earlier
version of this project built a whole packet simulator to get them.  This
module gets them from real traffic instead: take real test flows and apply a
network impairment of known severity, then measure accuracy.

  perturbation(kind, level)   jitter sigma, burst-loss rate, or bottleneck-
                              rate factor, at a chosen severity.  Accuracy vs severity is the
                              robustness curve; comparing FiLM / no-context /
                              no-augmentation models on the same curve is the
                              controlled experiment.
  counterfactual(kind)        destroy one kind of information and see how
                              much accuracy it was carrying:
                                zero_timing     every gap -> 0
                                shuffle_timing  gaps permuted within the flow
                                constant_size   every size -> the flow's mean
                                shuffle_order   packets permuted (gap travels
                                                with its packet)
                                flip_direction  up <-> down
                                swap_timing     gaps taken from ANOTHER flow
                                swap_sizes      sizes taken from another flow
                              The two "swap" tests are the cleanest: the
                              inserted values are real, in-distribution
                              values -- just wrong for this flow.  "zero
                              timing" also removes information but makes the
                              flow's duration 0 and its throughput estimate
                              infinite, i.e. an input never seen in training,
                              so its drop mixes "information lost" with
                              "out-of-distribution input".
                              This answers "what does the model actually
                              use?" with a number instead of a saliency map.

Both return a transform for `eval.inference.predict`, which recomputes the
context from the modified packets -- so the FiLM path sees the impaired path
too.  (The CESNET statistics stream describes the finished flow and cannot be
recomputed from 30 packets; it is left untouched, which is exactly why the
counterfactuals are also run on the sequence-only model.)
"""
from __future__ import annotations

import torch

from ..train import augment as A


def _permute_valid(x_list, lengths, keep_first: bool = False):
    B, L = x_list[0].shape
    pos = torch.arange(L, device=lengths.device).expand(B, L)
    valid = pos < lengths[:, None]
    key = torch.where(valid, torch.rand(B, L, device=lengths.device), 2.0 + pos.float())
    if keep_first:
        key[:, 0] = -1.0
    order = key.argsort(1)
    return [x.gather(1, order) for x in x_list]


def perturbation(kind: str, level: float):
    def f(dt, d, s, ln):
        B = dt.shape[0]
        full = lambda v: torch.full((B,), float(v), device=dt.device)
        if level == 0:
            return dt, d, s, ln
        if kind == "jitter":
            return A.jitter(dt, ln, sigma_s=full(level)), d, s, ln
        if kind == "loss":
            return A.loss(dt, d, s, ln, p_enter=full(level), p_leave=full(0.5))
        if kind == "rate":
            return A.rate(dt, ln, factor=full(level)), d, s, ln
        if kind == "first_gap":
            # NOT a network impairment: a constant propagation delay shifts every
            # arrival equally and never appears in inter-arrival times.  Kept only
            # to reproduce the ADR 0012 finding (an off-distribution first gap).
            dt = dt.clone()
            dt[:, 0] += level
            return dt, d, s, ln
        raise ValueError(kind)
    return f


def counterfactual(kind: str):
    def f(dt, d, s, ln):
        v = (torch.arange(dt.shape[1], device=dt.device)[None, :] < ln[:, None]).to(dt.dtype)
        if kind == "zero_timing":
            return dt * 0, d, s, ln
        if kind == "shuffle_timing":
            (dt2,) = _permute_valid([dt], ln, keep_first=True)
            return dt2, d, s, ln
        if kind == "constant_size":
            mean = (s * v).sum(1, keepdim=True) / v.sum(1, keepdim=True).clamp(min=1)
            return dt, d, mean * v, ln
        if kind == "shuffle_order":
            dt2, d2, s2 = _permute_valid([dt, d, s], ln)
            return dt2, d2, s2, ln
        if kind == "flip_direction":
            return dt, -d, s, ln
        if kind in ("swap_timing", "swap_sizes"):
            donor = torch.roll(torch.arange(dt.shape[0], device=dt.device), 1)
            pos = torch.arange(dt.shape[1], device=dt.device)[None, :]
            take = pos % ln[donor].clamp(min=1)[:, None]      # cycle a shorter donor
            if kind == "swap_timing":
                new = dt[donor].gather(1, take) * v
                new[:, 0] = dt[:, 0]
                return new, d, s, ln
            return dt, d, s[donor].gather(1, take) * v, ln
        raise ValueError(kind)
    return f


def prefix(k: int):
    def f(dt, d, s, ln):
        return A.prefix(dt, d, s, ln, torch.full_like(ln, k))
    return f


PERTURBATIONS = {
    "jitter": [0.0, 0.002, 0.005, 0.01, 0.02, 0.05],   # sigma, seconds
    "loss": [0.0, 0.01, 0.03, 0.1, 0.2],               # Gilbert-Elliott entry prob.
    "rate": [0.25, 0.5, 1.0, 2.0, 4.0],                # bottleneck-rate factor on gaps
}
COUNTERFACTUALS = ["swap_timing", "swap_sizes", "shuffle_timing", "shuffle_order",
                   "zero_timing", "constant_size", "flip_direction"]
