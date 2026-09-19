"""Channel augmentations.

Cropping and colour jitter mean nothing here.  The augmentations that make
sense are the ones the *network* could have applied to the same application
behaviour -- which is what makes them label-preserving by construction rather
than by hope.  Each one below is a transform with a physical story:

  queueing   a standing queue adds delay that grows and drains
  jitter     correlated delay noise, not i.i.d. -- real jitter clusters
  loss       drop packets and merge their gaps, which is exactly what an
             observer downstream of a lossy link records
  rate       a different bottleneck rate stretches every gap
  crop       an observer that joined the flow late
  prefix     the early-classification view: the first k packets only

`validate_augmentations` in flowprism.eval checks the claim rather than
trusting it: augmented flows from condition A should be hard to tell apart from
real flows captured at condition B.  If they are easy to tell apart, the
augmentation is teaching the encoder an artefact.
"""

from __future__ import annotations

import numpy as np


def apply_queueing(dt, rng, load=None):
    """Add an M/M/1-ish standing queue whose delay is differenced into the gaps."""
    load = load if load is not None else rng.uniform(0.3, 0.9)
    n = dt.size
    mean_q = 0.002 * load / max(1e-3, 1.0 - load)
    q = rng.exponential(mean_q, size=n)
    # smooth: queues persist across packets rather than being redrawn each time
    alpha = 0.85
    for i in range(1, n):
        q[i] = alpha * q[i - 1] + (1 - alpha) * q[i]
    out = dt + np.diff(np.concatenate(([q[0]], q)))
    return np.maximum(out, 0.0).astype(np.float32)


def apply_jitter(dt, rng, sigma_s=None, rho=0.7):
    sigma_s = sigma_s if sigma_s is not None else rng.uniform(0.0005, 0.02)
    z = rng.standard_normal(dt.size)
    for i in range(1, dt.size):
        z[i] = rho * z[i - 1] + np.sqrt(1 - rho ** 2) * z[i]
    j = np.abs(z) * sigma_s
    out = dt + np.diff(np.concatenate(([j[0]], j)))
    return np.maximum(out, 0.0).astype(np.float32)


def apply_loss(dt, direction, size, rng, p=None):
    """Drop packets in bursts; the dropped packet's gap folds into its successor."""
    p = p if p is not None else rng.uniform(0.002, 0.03)
    n = dt.size
    if n < 8:
        return dt, direction, size
    keep = np.ones(n, dtype=bool)
    i = 1
    while i < n:
        if rng.random() < p:
            burst = min(int(rng.integers(1, 6)), n - i)
            keep[i:i + burst] = False
            i += burst
        i += 1
    if keep.sum() < 4:
        return dt, direction, size
    # merge gaps of dropped packets into the next surviving one
    merged, acc = [], 0.0
    for k in range(n):
        acc += float(dt[k])
        if keep[k]:
            merged.append(acc)
            acc = 0.0
    return (np.asarray(merged, dtype=np.float32), direction[keep], size[keep])


def apply_rate_scale(dt, rng, lo=0.6, hi=1.8):
    return (dt * rng.uniform(lo, hi)).astype(np.float32)


def apply_crop(dt, direction, size, rng, min_frac=0.5):
    n = dt.size
    if n < 16:
        return dt, direction, size
    k = int(n * rng.uniform(min_frac, 1.0))
    s = int(rng.integers(0, n - k + 1))
    d = dt[s:s + k].copy()
    d[0] = 0.0  # the observer's clock starts when it starts watching
    return d, direction[s:s + k], size[s:s + k]


AUG_NAMES = ("queueing", "jitter", "loss", "rate", "crop")


def augment(dt, direction, size, rng, strength: float = 1.0, enabled=AUG_NAMES):
    """Compose a random subset.  `strength` scales how many are applied."""
    dt = dt.astype(np.float32).copy()
    direction = direction.copy()
    size = size.copy()
    for name in enabled:
        if rng.random() > 0.5 * strength:
            continue
        if name == "queueing":
            dt = apply_queueing(dt, rng)
        elif name == "jitter":
            dt = apply_jitter(dt, rng)
        elif name == "loss":
            dt, direction, size = apply_loss(dt, direction, size, rng)
        elif name == "rate":
            dt = apply_rate_scale(dt, rng)
        elif name == "crop":
            dt, direction, size = apply_crop(dt, direction, size, rng)
    return dt, direction, size
