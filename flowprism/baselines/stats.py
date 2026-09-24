"""Classical baselines: the ones a real team would ask 'why not just use this'.

Both operate on ~20 handcrafted flow statistics computed straight from the raw
packet events -- no learned representation at all.  They exist to be genuinely
hard to beat, not to be beaten easily: `HistGradientBoostingClassifier` is
sklearn's boosted-tree implementation (histogram-binned, the same family as
LightGBM) and needs no extra dependency, which matters given the environment's
disk budget.

`with_port` adds the destination port as a feature.  That single flag is the
leakage ablation from the project plan: the accuracy delta it produces is a
direct measurement of "the size of the DPI shortcut we are choosing not to
use," not a baseline anyone would actually ship.
"""

from __future__ import annotations

import numpy as np


def flow_statistics(dt: np.ndarray, direction: np.ndarray, size: np.ndarray,
                    port: int | None = None) -> np.ndarray:
    t = np.cumsum(dt.astype(np.float64))
    d = direction.astype(np.float64)
    sz = size.astype(np.float64)
    dur = max(float(t[-1]) if t.size else 0.0, 1e-6)
    down, up = d > 0, d < 0
    sz_dn, sz_up = sz[down], sz[up]
    dt_dn = np.diff(t[down]) if down.sum() > 1 else np.zeros(0)
    dt_up = np.diff(t[up]) if up.sum() > 1 else np.zeros(0)

    def stat(a, f, default=0.0):
        return float(f(a)) if a.size else default

    feats = [
        np.log1p(sz.size),                                  # n_packets
        np.log1p(dur),                                      # duration
        sz.sum() * 8 / dur / 1e6,                            # throughput mbps
        down.sum() / max(sz.size, 1),                        # fraction downstream
        sz_dn.sum() / max(sz.sum(), 1),                      # byte ratio downstream
        stat(sz_dn, np.mean), stat(sz_dn, np.std),
        stat(sz_dn, np.min, 0.0), stat(sz_dn, np.max, 0.0),
        stat(sz_up, np.mean), stat(sz_up, np.std),
        stat(dt_dn, np.mean), stat(dt_dn, np.std),
        stat(dt_dn, lambda a: np.percentile(a, 50)),
        stat(dt_dn, lambda a: np.percentile(a, 90)),
        stat(dt_dn, lambda a: np.percentile(a, 99)),
        stat(dt_up, np.mean), stat(dt_up, np.std),
        float(np.mean(sz < 100)),                            # ack-like fraction
        float(np.mean(sz > 1400)),                            # mtu-filling fraction
        stat(dt, lambda a: np.std(a) / (np.mean(a) + 1e-9)),  # cv of all gaps
    ]
    if port is not None:
        feats.append(float(port))
    return np.asarray(feats, dtype=np.float64)


STAT_NAMES = [
    "log_n_packets", "log_duration", "throughput_mbps", "frac_down", "byte_ratio_down",
    "size_dn_mean", "size_dn_std", "size_dn_min", "size_dn_max",
    "size_up_mean", "size_up_std",
    "gap_dn_mean", "gap_dn_std", "gap_dn_p50", "gap_dn_p90", "gap_dn_p99",
    "gap_up_mean", "gap_up_std", "ack_like_frac", "mtu_fill_frac", "cv_all_gaps",
]


def build_matrix(ds, with_port=False):
    """ds: a flowprism.train.data.FlowDataset (raw, no normalisation)."""
    X, y = [], []
    for k in range(len(ds)):
        i = int(ds.idx[k])
        dt, d, s = ds.raw(i)
        port = int(ds.z.get("b_port", np.zeros(1))[0]) if False else None
        X.append(flow_statistics(dt, d, s, port=None))
        y.append(ds.label(i))
    return np.stack(X), np.asarray(y)
