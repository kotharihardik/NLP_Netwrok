"""From assembled flows to model inputs.

Two very different things come out of here and the separation is the point of
the whole project:

  TOKENS   the per-packet event sequence -- direction, size, and the gap since
           the previous packet.  This is the application's fingerprint, and it
           is what the encoder reads.

  CONTEXT  what can be *estimated* about the path from the same observations --
           RTT, jitter, throughput, burstiness.  This is the nuisance variable.
           It conditions the encoder (FiLM) and never reaches the classifier.

Everything here is computable by a passive observer of an encrypted flow.  In
particular there is no RTT ground truth: on QUIC the ACKs are inside the
encrypted payload, so the estimators below work from request/response timing
alone and are frankly weak.  That weakness is real and is modelled explicitly
-- every context field carries a validity bit, so the encoder is told
"unmeasured" rather than being handed an imputed zero it cannot distinguish
from a genuine reading.

Deliberately absent: ports, addresses, TTL.  Port alone would add several
accuracy points and would be worthless in a deployment where everything is
UDP/443; `with_port` exists solely so the leakage ablation can measure it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..flowd.record import FlowRecord

MTU = 1500.0
N_TOKEN_FEATURES = 7

CONTEXT_FIELDS = [
    "rtt_hs_ms", "rtt_min_ms", "rtt_med_ms", "rtt_spread_ms",
    "ipdv_down_ms", "ipdv_up_ms",
    "thr_down_mbps", "thr_up_mbps",
    "duty_cycle_down", "burst_rate_down", "burst_bytes_down",
    "cv_dt_down", "gap_ratio_down",
    "byte_ratio", "pkt_ratio", "log_n_packets", "log_duration",
]
N_CONTEXT = len(CONTEXT_FIELDS)
# fields whose value can genuinely be unavailable; the rest are always defined
MASKED_FIELDS = {"rtt_hs_ms", "rtt_min_ms", "rtt_med_ms", "rtt_spread_ms",
                 "ipdv_down_ms", "ipdv_up_ms", "cv_dt_down", "gap_ratio_down"}


@dataclass
class FlowFeatures:
    tokens: np.ndarray     # (n, N_TOKEN_FEATURES) float32
    dt: np.ndarray         # (n,) float32 seconds -- the SSM discretisation step
    context: np.ndarray    # (N_CONTEXT,) float32
    context_mask: np.ndarray  # (N_CONTEXT,) float32, 1 = measured
    n_packets: int
    label: dict


def _rtt_samples(t: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Request/response gaps: an upstream packet followed by a downstream reply.

    This is what is left when ACK timing is encrypted away.  It is an *upper*
    bound on RTT -- server think time is folded in -- so the minimum across
    samples is the least-contaminated estimate of the base path, and the spread
    between the minimum and the median is a queueing-delay proxy.
    """
    if t.size < 2:
        return np.zeros(0, dtype=np.float32)
    up = np.flatnonzero(d < 0)
    down = np.flatnonzero(d > 0)
    if up.size == 0 or down.size == 0:
        return np.zeros(0, dtype=np.float32)

    # Only upstream packets that *look like requests* are usable.  On a
    # bidirectional near-CBR flow -- a video call, a game -- there is always a
    # downstream packet a millisecond after any upstream one, so pairing
    # indiscriminately returns the tick interval rather than the RTT and the
    # minimum collapses to zero.  Requiring the upstream packet to follow a
    # quiet period is the same heuristic a passive monitor has to use.
    quiet = np.full(up.size, True)
    if up.size > 1:
        gaps = np.diff(t[up])
        thresh = max(0.005, float(np.median(gaps)) * 2.0)
        quiet[1:] = gaps > thresh
    up = up[quiet]
    if up.size == 0:
        return np.zeros(0, dtype=np.float32)

    idx = np.searchsorted(down, up, side="right")
    ok = idx < down.size
    if not ok.any():
        return np.zeros(0, dtype=np.float32)
    return (t[down[idx[ok]]] - t[up[ok]]).astype(np.float32)


def _ipdv(t: np.ndarray) -> tuple[float, bool]:
    """RFC 3393 inter-packet delay variation: mean |change in gap|."""
    if t.size < 3:
        return 0.0, False
    return float(np.mean(np.abs(np.diff(np.diff(t))))) * 1e3, True


def _bursts(t: np.ndarray, sz: np.ndarray, gap_s: float = 0.05):
    """Split a direction's packets into bursts separated by quiet gaps."""
    if t.size == 0:
        return 0, 0.0, 0.0
    edges = np.flatnonzero(np.diff(t) > gap_s) + 1
    starts = np.concatenate(([0], edges))
    stops = np.concatenate((edges, [t.size]))
    n = starts.size
    active = float(np.sum(t[stops - 1] - t[starts]))
    mean_bytes = float(np.mean([sz[a:b].sum() for a, b in zip(starts, stops)]))
    return n, active, mean_bytes


def extract(rec: FlowRecord, with_port: bool = False) -> FlowFeatures:
    n = len(rec)
    dt = rec.dt.astype(np.float32)
    t = np.cumsum(dt, dtype=np.float64)
    d = rec.direction.astype(np.float32)
    sz = rec.size.astype(np.float32)

    # ---- tokens -------------------------------------------------------
    size_norm = np.clip(sz / MTU, 0.0, 1.5)
    tokens = np.stack([
        size_norm,
        d,
        size_norm * d,                       # signed size: direction and volume at once
        np.log1p(dt * 1e3),                  # gap in ms, log-compressed over 6 decades
        np.log1p(t),                         # position in the flow, in real time
        (sz < 100).astype(np.float32),       # ack-like
        (sz > 1400).astype(np.float32),      # mtu-filling
    ], axis=1).astype(np.float32)

    # ---- context ------------------------------------------------------
    ctx = np.zeros(N_CONTEXT, dtype=np.float32)
    msk = np.ones(N_CONTEXT, dtype=np.float32)
    F = {name: i for i, name in enumerate(CONTEXT_FIELDS)}

    def put(name, value, valid=True):
        ctx[F[name]] = float(value) if valid and np.isfinite(value) else 0.0
        msk[F[name]] = 1.0 if (valid and np.isfinite(value)) else 0.0

    dur = max(float(t[-1]) if n else 0.0, 1e-6)
    down, up = d > 0, d < 0
    t_dn, t_up = t[down], t[up]
    sz_dn, sz_up = sz[down], sz[up]

    # handshake RTT: only defined if the initiator actually spoke first
    hs_ok = n >= 2 and d[0] < 0 and np.any(down)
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
    put("thr_up_mbps", sz_up.sum() * 8 / dur / 1e6)

    nb, active, mean_b = _bursts(t_dn, sz_dn)
    put("duty_cycle_down", active / dur)
    put("burst_rate_down", nb / dur)
    put("burst_bytes_down", np.log1p(mean_b))

    gd = np.diff(t_dn)
    ok = gd.size >= 4 and gd.mean() > 0
    put("cv_dt_down", gd.std() / gd.mean() if ok else 0.0, ok)
    # a heavy upper tail relative to the median is what retransmission timeouts
    # look like when you cannot see sequence numbers
    put("gap_ratio_down",
        np.log1p(np.percentile(gd, 99) / max(np.median(gd), 1e-6)) if ok else 0.0, ok)

    tot_b = max(rec.n_bytes, 1)
    put("byte_ratio", rec.bytes_down / tot_b)
    put("pkt_ratio", rec.n_down / max(rec.n_packets, 1))
    put("log_n_packets", np.log1p(rec.n_packets))
    put("log_duration", np.log1p(rec.duration))

    label = dict(rec.label)
    if with_port:  # leakage ablation only
        label["_port"] = rec.b_port
    return FlowFeatures(tokens, dt, ctx, msk, rec.n_packets, label)


class Normaliser:
    """Per-feature standardisation, fit on the training split only.

    Context statistics are computed over *measured* values only -- averaging in
    the zeros used for unmeasured fields would drag the mean toward zero in
    proportion to how often the field is missing, which is exactly the kind of
    quiet bug the validity mask exists to prevent.
    """

    def __init__(self):
        self.tok_mean = self.tok_std = None
        self.ctx_mean = self.ctx_std = None

    def fit(self, feats: list[FlowFeatures]) -> "Normaliser":
        tok = np.concatenate([f.tokens for f in feats], axis=0)
        self.tok_mean = tok.mean(0)
        self.tok_std = tok.std(0) + 1e-6
        ctx = np.stack([f.context for f in feats])
        msk = np.stack([f.context_mask for f in feats])
        cnt = msk.sum(0) + 1e-6
        self.ctx_mean = (ctx * msk).sum(0) / cnt
        var = (((ctx - self.ctx_mean) ** 2) * msk).sum(0) / cnt
        self.ctx_std = np.sqrt(var) + 1e-6
        return self

    def apply(self, f: FlowFeatures) -> FlowFeatures:
        return FlowFeatures(
            tokens=((f.tokens - self.tok_mean) / self.tok_std).astype(np.float32),
            dt=f.dt,
            context=(((f.context - self.ctx_mean) / self.ctx_std) * f.context_mask
                     ).astype(np.float32),
            context_mask=f.context_mask,
            n_packets=f.n_packets,
            label=f.label,
        )

    def state_dict(self) -> dict:
        return {k: getattr(self, k) for k in
                ("tok_mean", "tok_std", "ctx_mean", "ctx_std")}

    def load_state_dict(self, d: dict) -> "Normaliser":
        for k, v in d.items():
            setattr(self, k, np.asarray(v))
        return self
