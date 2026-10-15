"""Differential test: the batched on-device features must equal the reference.

`flowprism.features.extract` is written for obviousness; `features.batched`
is written for speed.  A disagreement here is a bug in one of them, and this
test is the only thing that would ever notice -- a model trained on subtly
different context values than the documented definition would still train.
"""
import numpy as np
import pytest
import torch

from flowprism.features import extract as ref
from flowprism.features.batched import batch_context, batch_tokens


def _random_flows(n=400, L=32, seed=0):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, L + 1, n)
    dt = np.zeros((n, L), np.float32)
    d = np.zeros((n, L), np.int8)
    s = np.zeros((n, L), np.int32)
    for i, k in enumerate(lengths):
        kind = rng.integers(3)
        if kind == 0:     # ms-quantised exporter (CESNET-like): many exact zeros
            g = np.round(rng.exponential(0.02, k), 3)
        elif kind == 1:   # continuous timing (MIRAGE-like)
            g = rng.exponential(0.05, k)
        else:             # periodic with idle gaps
            g = np.where(rng.random(k) < 0.2, rng.uniform(0.06, 2.0, k), 0.016)
        g[0] = 0.0
        dt[i, :k] = g
        d[i, :k] = np.where(rng.random(k) < rng.uniform(0.2, 0.8), 1, -1)
        s[i, :k] = np.where(rng.random(k) < 0.2, 0, rng.integers(20, 1500, k))
    return dt, d, s, lengths


@pytest.mark.parametrize("window", [None, 8])
def test_batched_context_matches_reference(window):
    dt, d, s, lengths = _random_flows()
    ctx_b, msk_b = batch_context(torch.from_numpy(dt).double(), torch.from_numpy(d),
                                 torch.from_numpy(s), torch.from_numpy(lengths),
                                 window=window)
    for i, k in enumerate(lengths):
        w = k if window is None else min(k, window)
        ctx_r, msk_r = ref.context(dt[i, :w], d[i, :w], s[i, :w])
        np.testing.assert_array_equal(msk_b[i].numpy(), msk_r,
                                      err_msg=f"mask differs, flow {i}")
        np.testing.assert_allclose(ctx_b[i].numpy(), ctx_r, rtol=2e-5, atol=1e-4,
                                   err_msg=f"context differs, flow {i}: "
                                   f"{list(zip(ref.CONTEXT_FIELDS, ctx_b[i].tolist(), ctx_r.tolist()))}")


def test_batched_tokens_match_reference():
    dt, d, s, lengths = _random_flows(n=100)
    tok = batch_tokens(torch.from_numpy(dt), torch.from_numpy(d), torch.from_numpy(s),
                       torch.from_numpy(lengths))
    for i, k in enumerate(lengths):
        np.testing.assert_allclose(tok[i, :k].numpy(), ref.tokens(dt[i, :k], d[i, :k], s[i, :k]),
                                   rtol=1e-5, atol=1e-5)
        assert (tok[i, k:] == 0).all(), "padding must be exactly zero"
