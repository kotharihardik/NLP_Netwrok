"""Reference feature extraction: one flow at a time, in NumPy, written for clarity.

Two different things come out of a flow, and keeping them apart is the point
of the whole project:

  TOKENS   the per-packet event sequence -- direction, size, and the gap since
           the previous packet.  This is the application's fingerprint, and it
           is what the encoder reads.

  CONTEXT  what can be *estimated* about the network path from the same
           observations -- RTT, jitter, throughput, burstiness.  This is the
           nuisance variable.  It conditions the encoder through FiLM and never
           reaches the classifier head.

Everything here is computable by a passive observer of an encrypted flow, and
-- since the refactor -- from the *observed packets only*.  An earlier version
read whole-flow totals (bytes, duration) from exporter metadata into the
context, which meant an augmented or truncated sequence was paired with a
context describing the original, full flow.  Now the context is a pure function
of the packets the model actually sees, so it stays consistent under
augmentation, prefix truncation (streaming) and perturbation tests.

This module is the *reference* implementation.  Training uses the batched,
on-device version in `flowprism.features.batched`, and
`tests/test_features.py` checks the two agree field by field -- the same
"two implementations, one oracle" discipline the flow assembler used to have.

There is no RTT ground truth: on QUIC the ACKs are encrypted, so the estimators
below work from request/response timing alone and are frankly weak.  Every
context field carries a validity bit, so the encoder is told "unmeasured"
rather than handed an imputed zero it cannot tell apart from a real reading.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data.record import FlowRecord

MTU = 1500.0
N_TOKEN_FEATURES = 7
CONTEXT_WINDOW = 8   # packets the path estimate is taken from; see batched.py

CONTEXT_FIELDS = [
    "rtt_hs_ms", "rtt_min_ms", "rtt_med_ms", "rtt_spread_ms",
    "ipdv_down_ms", "ipdv_up_ms",
    "thr_down_mbps", "thr_up_mbps",
    "duty_cycle_down", "burst_rate_down", "burst_bytes_down",
    "cv_dt_down", "gap_ratio_down",
    "byte_ratio", "pkt_ratio", "log_n_packets", "log_duration",
]
N_CONTEXT = len(CONTEXT_FIELDS)
# Heavy-tailed, non-negative fields: log1p'd before standardisation, because a
# z-score of a quantity spanning four decades is dominated by its tail.
LOG_FIELDS = ("rtt_hs_ms", "rtt_min_ms", "rtt_med_ms", "rtt_spread_ms",
              "ipdv_down_ms", "ipdv_up_ms", "thr_down_mbps", "thr_up_mbps",
              "burst_rate_down")
LOG_FIELD_IDX = [CONTEXT_FIELDS.index(f) for f in LOG_FIELDS]


@dataclass
class FlowFeatures:
    tokens: np.ndarray        # (n, N_TOKEN_FEATURES) float32
    dt: np.ndarray            # (n,) float32 seconds -- the SSM discretisation step
    context: np.ndarray       # (N_CONTEXT,) float32
    context_mask: np.ndarray  # (N_CONTEXT,) float32, 1 = measured


def tokens(dt: np.ndarray, direction: np.ndarray, size: np.ndarray) -> np.ndarray:
    dtf = dt.astype(np.float32)
    t = np.cumsum(dtf, dtype=np.float64)
    d = direction.astype(np.float32)
    sz = size.astype(np.float32)
    sn = np.clip(sz / MTU, 0.0, 1.5)
    return np.stack([
        sn,
        d,
        sn * d,                          # signed size: direction and volume at once
        np.log1p(dtf * 1e3),             # gap in ms, log-compressed over 6 decades
        np.log1p(t),                     # position in the flow, in real time
        (sz < 100).astype(np.float32),   # ack-like
        (sz > 1400).astype(np.float32),  # mtu-filling
    ], axis=1).astype(np.float32)


def _rtt_samples(t: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Request/response gaps: an upstream packet followed by a downstream reply.

    This is what is left when ACK timing is encrypted away.  It is an *upper*
    bound on RTT -- server think time is folded in -- so the minimum across
    samples is the least-contaminated estimate of the base path, and the spread
    between the minimum and the median is a queueing-delay proxy.
    """
    if t.size < 2:
        return np.zeros(0, dtype=np.float64)
    up = np.flatnonzero(d < 0)
    down = np.flatnonzero(d > 0)
    if up.size == 0 or down.size == 0:
        return np.zeros(0, dtype=np.float64)
    # Only upstream packets that *look like requests* are usable.  On a
    # bidirectional near-CBR flow there is always a downstream packet a
    # millisecond after any upstream one, so pairing indiscriminately returns
    # the tick interval, not the RTT.  Requiring the upstream packet to follow
    # a quiet period is the heuristic a passive monitor has to use.
    quiet = np.full(up.size, True)
    if up.size > 1:
        gaps = np.diff(t[up])
        thresh = max(0.005, float(np.median(gaps)) * 2.0)
        quiet[1:] = gaps > thresh
    up = up[quiet]
    idx = np.searchsorted(down, up, side="right")
    ok = idx < down.size
    return t[down[idx[ok]]] - t[up[ok]]


def _ipdv(t: np.ndarray) -> tuple[float, bool]:
    """RFC 3393 inter-packet delay variation: mean |change in gap|, in ms."""
    if t.size < 3:
        return 0.0, False
    return float(np.mean(np.abs(np.diff(np.diff(t))))) * 1e3, True


def _bursts(t: np.ndarray, sz: np.ndarray, gap_s: float = 0.05):
    """Split one direction's packets into bursts separated by quiet gaps."""
    if t.size == 0:
        return 0, 0.0, 0.0
    edges = np.flatnonzero(np.diff(t) > gap_s) + 1
    starts = np.concatenate(([0], edges))
    stops = np.concatenate((edges, [t.size]))
    active = float(np.sum(t[stops - 1] - t[starts]))
    mean_bytes = float(sz.sum()) / starts.size
    return starts.size, active, mean_bytes


def context(dt: np.ndarray, direction: np.ndarray, size: np.ndarray):
    """(context, mask) from the observed packets only."""
    n = dt.size
    t = np.cumsum(dt.astype(np.float32), dtype=np.float64)
    d = direction.astype(np.float32)
    sz = size.astype(np.float64)
    ctx = np.zeros(N_CONTEXT, dtype=np.float64)
    msk = np.ones(N_CONTEXT, dtype=np.float32)
    F = {name: i for i, name in enumerate(CONTEXT_FIELDS)}

    def put(name, value, valid=True):
        ok = bool(valid) and np.isfinite(value)
        ctx[F[name]] = float(value) if ok else 0.0
        msk[F[name]] = 1.0 if ok else 0.0

    dur = max(float(t[-1]) if n else 0.0, 1e-6)
    down, up = d > 0, d < 0
    t_dn, t_up = t[down], t[up]
    sz_dn = sz[down]

    # handshake RTT: only defined if the client actually spoke first
    hs_ok = n >= 2 and d[0] < 0 and bool(np.any(down))
    put("rtt_hs_ms", (t[np.flatnonzero(down)[0]] - t[0]) * 1e3 if hs_ok else 0.0, hs_ok)

    s = _rtt_samples(t, d)
    s = s[(s > 0) & (s < 5.0)]
    have = s.size >= 3
    put("rtt_min_ms", np.min(s) * 1e3 if have else 0.0, have)
    put("rtt_med_ms", np.median(s) * 1e3 if have else 0.0, have)
    put("rtt_spread_ms", (np.median(s) - np.min(s)) * 1e3 if have else 0.0, have)

    v, ok = _ipdv(t_dn); put("ipdv_down_ms", v, ok)
    v, ok = _ipdv(t_up); put("ipdv_up_ms", v, ok)

    put("thr_down_mbps", sz_dn.sum() * 8 / dur / 1e6)
    put("thr_up_mbps", sz[up].sum() * 8 / dur / 1e6)

    nb, active, mean_b = _bursts(t_dn, sz_dn)
    put("duty_cycle_down", active / dur)
    put("burst_rate_down", nb / dur)
    put("burst_bytes_down", np.log1p(mean_b))

    gd = np.diff(t_dn)
    ok = gd.size >= 4 and gd.mean() > 0
    put("cv_dt_down", gd.std() / gd.mean() if ok else 0.0, ok)
    # a heavy upper tail relative to the median is what retransmission
    # timeouts look like when you cannot see sequence numbers
    put("gap_ratio_down",
        np.log1p(np.percentile(gd, 99) / max(np.median(gd), 1e-6)) if ok else 0.0, ok)

    put("byte_ratio", sz_dn.sum() / max(sz.sum(), 1.0))
    put("pkt_ratio", down.sum() / max(n, 1))
    put("log_n_packets", np.log1p(n))
    put("log_duration", np.log1p(float(t[-1]) if n else 0.0))
    return ctx.astype(np.float32), msk


def transform_context(ctx: np.ndarray) -> np.ndarray:
    out = ctx.copy()
    out[..., LOG_FIELD_IDX] = np.log1p(np.maximum(out[..., LOG_FIELD_IDX], 0.0))
    return out


def extract(rec: FlowRecord, window: int | None = CONTEXT_WINDOW) -> FlowFeatures:
    """Tokens for the whole observed sequence; context from its first `window` packets."""
    w = len(rec) if window is None else min(window, len(rec))
    ctx, msk = context(rec.dt[:w], rec.direction[:w], rec.size[:w])
    return FlowFeatures(tokens(rec.dt, rec.direction, rec.size),
                        rec.dt.astype(np.float32), ctx, msk)
