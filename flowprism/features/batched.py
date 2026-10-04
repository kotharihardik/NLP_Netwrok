"""Batched, on-device tokens and context -- the fast path used in training.

`flowprism.features.extract` is the readable one-flow-at-a-time reference;
this module computes exactly the same quantities for a whole padded batch in a
handful of tensor ops, on whatever device the model runs on.  Two reasons it
exists, both measured rather than assumed:

  1. Speed.  With the model compiled, the old per-flow NumPy data loader became
     the bottleneck.  Computing features on the device next to the model
     removes the Python per-flow loop from the training step entirely.
  2. Consistency.  Because context is recomputed from whatever packets the
     model is actually shown, an augmented, truncated or perturbed flow always
     comes with a context that describes *that* flow -- not the original one.

The price of two implementations is the risk that they drift apart, so
`tests/test_features.py` runs both on the same random flows and compares every
context field.  Anything the reference does (the quiet-period filter on RTT
samples, NumPy's median of an even count, linear-interpolated percentiles) is
reproduced here on purpose, not approximated.

Padding convention: positions >= length hold dt=0, direction=0, size=0, and
every quantity below is masked by position < length.
"""

from __future__ import annotations

import torch

from .extract import CONTEXT_WINDOW, LOG_FIELD_IDX, MTU, N_CONTEXT

_INF = float("inf")


def valid_mask(lengths: torch.Tensor, L: int) -> torch.Tensor:
    return torch.arange(L, device=lengths.device)[None, :] < lengths[:, None]


def batch_tokens(dt, direction, size, lengths):
    """(B, L, 7) tokens; identical definition to `extract.tokens`."""
    v = valid_mask(lengths, dt.shape[1]).to(dt.dtype)
    dt = dt * v
    t = torch.cumsum(dt, dim=1)
    d = direction.to(dt.dtype) * v
    sz = size.to(dt.dtype) * v
    sn = (sz / MTU).clamp(0.0, 1.5)
    tok = torch.stack([sn, d, sn * d, torch.log1p(dt * 1e3), torch.log1p(t),
                       (sz < 100).to(dt.dtype), (sz > 1400).to(dt.dtype)], dim=-1)
    return tok * v.unsqueeze(-1)


def _compact(x, sel):
    """Move the selected entries of each row to the front, keeping their order."""
    W = x.shape[1]
    pos = torch.arange(W, device=x.device).expand_as(sel)
    order = torch.where(sel, pos, pos + W).argsort(dim=1)
    return x.gather(1, order), sel.sum(1)


def _first(x, idx):
    return x.gather(1, idx.clamp(min=0).unsqueeze(1)).squeeze(1)


def _sorted_valid(x, valid):
    return torch.where(valid, x, torch.full_like(x, _INF)).sort(dim=1).values


def _median(sorted_x, cnt):
    lo = ((cnt - 1) // 2).clamp(min=0)
    hi = (cnt // 2).clamp(min=0)
    return 0.5 * (_first(sorted_x, lo) + _first(sorted_x, hi))


def _percentile(sorted_x, cnt, q):
    """NumPy's default (linear) percentile of the first `cnt` sorted values."""
    pos = q * (cnt - 1).clamp(min=0).to(sorted_x.dtype)
    f = pos.floor().long()
    c = torch.minimum(f + 1, (cnt - 1).clamp(min=0))
    lo, hi = _first(sorted_x, f), _first(sorted_x, c)
    return lo + (hi - lo) * (pos - f.to(pos.dtype))


def batch_context(dt, direction, size, lengths, window: int | None = CONTEXT_WINDOW):
    """(B, 17) context and (B, 17) validity mask from the first `window` packets."""
    if window is not None:
        dt, direction, size = dt[:, :window], direction[:, :window], size[:, :window]
        lengths = lengths.clamp(max=window)
    B, W = dt.shape
    dev, ft = dt.device, dt.dtype
    v = valid_mask(lengths, W)
    n = lengths
    t = torch.cumsum(dt * v, dim=1)
    d = direction.to(ft) * v
    sz = size.to(ft) * v
    down, up = (d > 0) & v, (d < 0) & v
    pos = torch.arange(W, device=dev).expand(B, W)

    t_last = torch.where(n > 0, _first(t, n - 1), torch.zeros_like(t[:, 0]))
    dur = t_last.clamp(min=1e-6)
    ctx = torch.zeros(B, N_CONTEXT, device=dev, dtype=ft)
    msk = torch.ones(B, N_CONTEXT, device=dev, dtype=ft)

    # 0 handshake RTT: client speaks first, time to the first server packet
    first_down = torch.where(down, pos, torch.full_like(pos, W)).min(1).values
    hs_ok = (n >= 2) & (d[:, 0] < 0) & down.any(1)
    ctx[:, 0] = torch.where(hs_ok, (_first(t, first_down.clamp(max=W - 1)) - t[:, 0]) * 1e3, 0.0)
    msk[:, 0] = hs_ok.to(ft)

    # 1-3 request/response RTT samples behind a quiet-period filter
    upt, n_up = _compact(t, up)
    ug = upt[:, 1:] - upt[:, :-1]
    ug_ok = torch.arange(W - 1, device=dev)[None, :] < (n_up - 1)[:, None]
    ug_med = _median(_sorted_valid(ug, ug_ok), n_up - 1)
    thresh = torch.clamp(2.0 * ug_med, min=0.005)
    quiet = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=dev),
                       ug > thresh[:, None]], dim=1)
    t_dn_only = torch.where(down, t, torch.full_like(t, _INF))
    suffix_min = torch.flip(torch.cummin(torch.flip(t_dn_only, [1]), 1).values, [1])
    next_down = torch.cat([suffix_min[:, 1:], torch.full_like(t[:, :1], _INF)], dim=1)
    samp, _ = _compact(next_down - t, up)
    s_ok = ((pos < n_up[:, None]) & quiet & torch.isfinite(samp)
            & (samp > 0) & (samp < 5.0))
    n_s = s_ok.sum(1)
    have = n_s >= 3
    ss = _sorted_valid(samp, s_ok)
    s_min, s_med = ss[:, 0], _median(ss, n_s)
    ctx[:, 1] = torch.where(have, s_min * 1e3, 0.0)
    ctx[:, 2] = torch.where(have, s_med * 1e3, 0.0)
    ctx[:, 3] = torch.where(have, (s_med - s_min) * 1e3, 0.0)
    msk[:, 1:4] = have.to(ft)[:, None]

    # 4-5 IPDV per direction: mean |second difference of arrival times|
    for col, sel in ((4, down), (5, up)):
        tc, cnt = _compact(t, sel)
        dd = (tc[:, 2:] - 2 * tc[:, 1:-1] + tc[:, :-2]).abs()
        ok2 = torch.arange(W - 2, device=dev)[None, :] < (cnt - 2)[:, None]
        mean = (dd * ok2).sum(1) / (cnt - 2).clamp(min=1)
        ok = cnt >= 3
        ctx[:, col] = torch.where(ok, mean * 1e3, 0.0)
        msk[:, col] = ok.to(ft)

    # 6-7 throughput
    bytes_dn = (sz * down).sum(1)
    ctx[:, 6] = bytes_dn * 8 / dur / 1e6
    ctx[:, 7] = (sz * up).sum(1) * 8 / dur / 1e6

    # 8-10 downstream bursts separated by > 50 ms of silence
    tdc, n_dn = _compact(t, down)
    gaps = tdc[:, 1:] - tdc[:, :-1]
    g_ok = torch.arange(W - 1, device=dev)[None, :] < (n_dn - 1)[:, None]
    edges = (gaps > 0.05) & g_ok
    nb = torch.where(n_dn > 0, 1 + edges.sum(1), torch.zeros_like(n_dn)).to(ft)
    span = torch.where(n_dn > 0, _first(tdc, n_dn - 1) - tdc[:, 0], 0.0)
    active = span - (gaps * edges).sum(1)
    ctx[:, 8] = active / dur
    ctx[:, 9] = nb / dur
    ctx[:, 10] = torch.log1p(torch.where(nb > 0, bytes_dn / nb.clamp(min=1), 0.0))

    # 11-12 downstream gap dispersion and tail
    m = (n_dn - 1).clamp(min=0)
    g_mean = (gaps * g_ok).sum(1) / m.clamp(min=1)
    g_std = ((((gaps - g_mean[:, None]) ** 2) * g_ok).sum(1) / m.clamp(min=1)).sqrt()
    ok = (m >= 4) & (g_mean > 0)
    gs = _sorted_valid(gaps, g_ok)
    g_med, g_p99 = _median(gs, m), _percentile(gs, m, 0.99)
    ctx[:, 11] = torch.where(ok, g_std / g_mean.clamp(min=1e-12), 0.0)
    ctx[:, 12] = torch.where(ok, torch.log1p(g_p99 / g_med.clamp(min=1e-6)), 0.0)
    msk[:, 11] = ok.to(ft)
    msk[:, 12] = ok.to(ft)

    # 13-16 volume and shape of what was observed
    ctx[:, 13] = bytes_dn / sz.sum(1).clamp(min=1.0)
    ctx[:, 14] = n_dn.to(ft) / n.clamp(min=1).to(ft)
    ctx[:, 15] = torch.log1p(n.to(ft))
    ctx[:, 16] = torch.log1p(t_last)
    return ctx, msk


def transform_context(ctx):
    out = ctx.clone()
    out[:, LOG_FIELD_IDX] = torch.log1p(out[:, LOG_FIELD_IDX].clamp(min=0.0))
    return out
