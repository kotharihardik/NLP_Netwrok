"""Channel augmentations, applied to a whole padded batch on the device.

Cropping and colour jitter mean nothing for packet sequences.  The
augmentations that make sense are the ones the *network* could have applied to
the same application behaviour -- which is what makes them label-preserving by
construction rather than by hope.  Each one has a physical story:

  queueing   a standing queue that grows and drains adds correlated delay
  jitter     AR(1)-correlated delay noise -- real jitter clusters, it is not i.i.d.
  loss       Gilbert-Elliott burst loss; a dropped packet's gap folds into its
             successor, which is exactly what a downstream observer records
  rate       a different bottleneck rate stretches every gap
  crop       an observer that started watching mid-flow
  prefix     the streaming view: only the first k packets have arrived yet

Implementation notes.  Both AR(1) processes are linear recurrences, so instead
of a Python loop over packets they are one matmul with a lower-triangular decay
matrix: x = e @ M^T with M[k, j] = c * a^(k-j).  Gilbert-Elliott is a two-state
Markov chain and genuinely sequential, so it loops over the (<=32) positions
with every flow in the batch updated at once.  Padding (positions >= length)
is forced back to zero after every op.

`tests/test_augmentations.py` checks the physical claims: gaps never go
negative, queueing never shortens a flow, loss keeps an in-order subset of the
packets and conserves elapsed time, rate scaling is exactly multiplicative.
"""

from __future__ import annotations

import torch

AUG_NAMES = ("queueing", "jitter", "loss", "rate", "crop")


def _valid(lengths, L):
    return torch.arange(L, device=lengths.device)[None, :] < lengths[:, None]


def _ar1_matrix(L, a, c, device, dtype):
    """M[k, j] = c * a^(k-j) for 1 <= j <= k, and a^k in column 0 (x_0 = e_0)."""
    k = torch.arange(L, device=device, dtype=dtype)
    expo = (k[:, None] - k[None, :]).clamp(min=0)
    M = torch.where(k[:, None] >= k[None, :], c * a ** expo, torch.zeros((), device=device, dtype=dtype))
    M[:, 0] = a ** k
    return M


def _apply_delay(dt, delay, valid):
    """Add a per-packet one-way delay process: gaps change by its first difference."""
    diff = torch.cat([torch.zeros_like(delay[:, :1]), delay[:, 1:] - delay[:, :-1]], dim=1)
    return torch.relu(dt + diff) * valid


def queueing(dt, lengths, load=None):
    B, L = dt.shape
    load = load if load is not None else torch.empty(B, device=dt.device).uniform_(0.3, 0.9)
    mean_q = 0.002 * load / (1.0 - load).clamp(min=1e-3)
    e = torch.empty(B, L, device=dt.device).exponential_() * mean_q[:, None]
    q = e @ _ar1_matrix(L, 0.85, 0.15, dt.device, dt.dtype).T
    return _apply_delay(dt, q, _valid(lengths, L))


def jitter(dt, lengths, sigma_s=None, rho=0.7):
    B, L = dt.shape
    sigma_s = sigma_s if sigma_s is not None else torch.empty(B, device=dt.device).uniform_(5e-4, 0.02)
    z = torch.randn(B, L, device=dt.device) @ _ar1_matrix(L, rho, (1 - rho ** 2) ** 0.5,
                                                           dt.device, dt.dtype).T
    return _apply_delay(dt, z.abs() * sigma_s[:, None], _valid(lengths, L))


def rate(dt, lengths, factor=None, lo=0.6, hi=1.8):
    B, L = dt.shape
    factor = factor if factor is not None else torch.empty(B, device=dt.device).uniform_(lo, hi)
    return dt * factor[:, None] * _valid(lengths, L)


def _compact_keep(dt, direction, size, lengths, keep):
    """Drop packets (keep=False), preserving order; merged gaps = elapsed time."""
    B, L = dt.shape
    pos = torch.arange(L, device=dt.device).expand(B, L)
    order = torch.where(keep, pos, pos + L).argsort(dim=1)
    t = torch.cumsum(dt, dim=1).gather(1, order)
    new_len = keep.sum(1)
    new_dt = torch.cat([t[:, :1], t[:, 1:] - t[:, :-1]], dim=1)
    v = _valid(new_len, L)
    return (torch.relu(new_dt) * v, direction.gather(1, order) * v,
            size.gather(1, order) * v, new_len)


def loss(dt, direction, size, lengths, p_enter=None, p_leave=None, min_keep=4):
    """Gilbert-Elliott burst loss.  Packet 0 is never dropped (the flow exists)."""
    B, L = dt.shape
    dev = dt.device
    p_enter = p_enter if p_enter is not None else torch.empty(B, device=dev).uniform_(0.002, 0.03)
    p_leave = p_leave if p_leave is not None else torch.empty(B, device=dev).uniform_(0.3, 0.7)
    u = torch.rand(B, L, device=dev)
    bad = torch.zeros(B, dtype=torch.bool, device=dev)
    drops = [bad]
    for k in range(1, L):
        bad = torch.where(bad, u[:, k] >= p_leave, u[:, k] < p_enter)
        drops.append(bad)
    keep = ~torch.stack(drops, dim=1) & _valid(lengths, L)
    ok = keep.sum(1) >= torch.clamp(lengths, max=min_keep)   # never shrink a flow below min_keep
    keep = torch.where(ok[:, None], keep, _valid(lengths, L))
    return _compact_keep(dt, direction, size, lengths, keep)


def crop(dt, direction, size, lengths, min_frac=0.5, min_len=16):
    """A contiguous window; the observer's clock starts when it starts watching."""
    B, L = dt.shape
    dev = dt.device
    k = torch.where(lengths >= min_len,
                    (lengths.float() * torch.empty(B, device=dev).uniform_(min_frac, 1.0)).long()
                    .clamp(min=1), lengths)
    start = (torch.rand(B, device=dev) * (lengths - k + 1).float()).long().clamp(min=0)
    idx = (start[:, None] + torch.arange(L, device=dev)[None, :]).clamp(max=L - 1)
    v = _valid(k, L)
    new_dt = dt.gather(1, idx) * v
    new_dt[:, 0] = torch.where(lengths >= min_len, torch.zeros_like(new_dt[:, 0]), new_dt[:, 0])
    return new_dt, direction.gather(1, idx) * v, size.gather(1, idx) * v, k


def prefix(dt, direction, size, lengths, k):
    """Keep the first k packets of each flow (k: (B,) tensor)."""
    new_len = torch.minimum(lengths, k)
    v = _valid(new_len, dt.shape[1])
    return dt * v, direction * v, size * v, new_len


def augment(dt, direction, size, lengths, strength=1.0, enabled=AUG_NAMES):
    """Each op is applied to a random half (x strength) of the batch."""
    B = dt.shape[0]
    for name in enabled:
        pick = torch.rand(B, device=dt.device) < 0.5 * strength
        if not bool(pick.any()):
            continue
        if name == "queueing":
            out = (queueing(dt, lengths), direction, size, lengths)
        elif name == "jitter":
            out = (jitter(dt, lengths), direction, size, lengths)
        elif name == "rate":
            out = (rate(dt, lengths), direction, size, lengths)
        elif name == "loss":
            out = loss(dt, direction, size, lengths)
        elif name == "crop":
            out = crop(dt, direction, size, lengths)
        else:
            raise ValueError(name)
        m = pick[:, None]
        dt = torch.where(m, out[0], dt)
        direction = torch.where(m, out[1], direction)
        size = torch.where(m, out[2], size)
        lengths = torch.where(pick, out[3], lengths)
    return dt, direction, size, lengths
