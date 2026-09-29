"""A real corpus, padded once into dense arrays, featurised on the device per batch.

The old loader was a `torch.utils.data.Dataset` that sliced one flow at a time
out of a ragged array, built its tokens in NumPy, ran each augmentation as a
Python loop over packets, and collated in Python.  Once the model was compiled
(one training step: 1.34 s eager on CPU -> 0.09 s compiled on MPS), that
per-flow Python became the bottleneck.

Here the ragged corpus is padded to (n_flows, max_len) exactly once at load
time.  A batch is then a single NumPy fancy-index gather, one host->device copy
of four small arrays, and everything else -- augmentation, tokens, context,
normalisation -- runs as batched tensor ops next to the model
(`flowprism.train.augment`, `flowprism.features.batched`).

Memory, CESNET 2-day corpus (1.62M flows x 30 packets): dt 195 MB (float32),
direction 49 MB (int8), size 97 MB (int16), stats 273 MB -- small enough to
keep resident on an 8 GB machine, which is what removes the per-epoch I/O.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..features.batched import batch_context, batch_tokens, transform_context, valid_mask
from ..features.extract import CONTEXT_WINDOW

# only what splits, samplers and probes read -- the 102-class name array alone is ~200 MB
META_KEYS = ("hour", "t_first", "duration", "device", "asn")


def _pad(z, max_len: int, chunk: int = 200_000):
    offs = z["offsets"].astype(np.int64)
    n = offs.size - 1
    lengths = np.minimum(np.diff(offs), max_len).astype(np.int64)
    L = int(lengths.max())
    dt_raw, dir_raw, size_raw = z["dt"], z["direction"], z["size"]
    out = {"lengths": lengths, "dt": np.zeros((n, L), np.float32),
           "direction": np.zeros((n, L), np.int8), "size": np.zeros((n, L), np.int16)}
    pos = np.arange(L)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        v = pos[None, :] < lengths[a:b, None]
        idx = np.where(v, offs[a:b, None] + pos[None, :], 0)
        out["dt"][a:b] = np.where(v, dt_raw[idx], 0.0)
        out["direction"][a:b] = np.where(v, dir_raw[idx], 0)
        out["size"][a:b] = np.where(v, np.clip(size_raw[idx], 0, 32767), 0)
    if "stats" in z.files:
        out["stats"] = z["stats"].astype(np.float32)
    return out


class PackedFlows:
    """Padded arrays live in an uncompressed `.npy` cache next to the corpus and
    are memory-mapped, not held as anonymous memory.  Measured reason: on an 8 GB
    machine the anonymous copy (~0.9 GB for CESNET) was pushed to swap, swap
    grew until the disk filled, and a training run died writing its
    checkpoint.  File-backed pages are simply dropped under pressure and
    re-read from SSD, and two processes (training + evaluation) share one copy."""

    def __init__(self, path: str, max_len: int = 32, label_field: str = "app",
                 classes: list[str] | None = None, use_stats: bool = True):
        z = np.load(path, allow_pickle=True)
        self.path = path
        cache = Path(str(path) + f".padded{max_len}")
        keys = ["lengths", "dt", "direction", "size"] + (["stats"] if "stats" in z.files else [])
        if not all((cache / f"{k}.npy").exists() for k in keys):
            cache.mkdir(parents=True, exist_ok=True)
            for k, arr in _pad(z, max_len).items():
                np.save(cache / f"{k}.tmp.npy", arr)
                (cache / f"{k}.tmp.npy").replace(cache / f"{k}.npy")   # atomic: no half-written cache
        mm = {k: np.load(cache / f"{k}.npy", mmap_mode="r") for k in keys}
        for arr in mm.values():      # one sequential read pulls the pages into the page cache:
            float(arr[::1].sum())    # warm random-access fetch 0.5 ms/batch vs 35 ms cold
        self.lengths = np.asarray(mm["lengths"])
        self.dt, self.direction, self.size = mm["dt"], mm["direction"], mm["size"]
        self.max_len = int(self.dt.shape[1])

        names = z[label_field]
        self.classes = sorted(set(names.tolist())) if classes is None else list(classes)
        cls = np.asarray(self.classes)
        at = np.clip(np.searchsorted(cls, names), 0, len(cls) - 1)
        self.y = np.where(cls[at] == names, at, -1).astype(np.int64)
        del names
        self.stats = mm["stats"] if use_stats and "stats" in mm else None
        self.meta = {k: z[k] for k in META_KEYS if k in z.files}
        # The "condition" the balanced sampler pairs across.  On real traffic
        # the only uncontrolled-but-real nuisance available for every flow is
        # the hour of capture.
        self.group = self.meta.get("hour", np.zeros(self.y.size, np.int64)).astype(np.int64)

    def __len__(self):
        return self.y.size

    @property
    def n_stats(self) -> int:
        return 0 if self.stats is None else int(self.stats.shape[1])

    def class_counts(self, idx) -> np.ndarray:
        return np.bincount(self.y[idx][self.y[idx] >= 0], minlength=len(self.classes))

    def fetch(self, idx, device) -> dict:
        """Raw padded arrays for `idx`, on `device` (direction/size as float)."""
        idx = np.asarray(idx)
        out = {
            "dt": torch.from_numpy(np.ascontiguousarray(self.dt[idx])).to(device),
            "direction": torch.from_numpy(np.ascontiguousarray(self.direction[idx])).to(device).float(),
            "size": torch.from_numpy(np.ascontiguousarray(self.size[idx])).to(device).float(),
            "lengths": torch.from_numpy(self.lengths[idx]).to(device),
            "y": torch.from_numpy(self.y[idx]).to(device),
        }
        if self.stats is not None:
            out["stats"] = torch.from_numpy(np.ascontiguousarray(self.stats[idx])).to(device)
        return out


def fit_normaliser(data: PackedFlows, idx: np.ndarray, ctx_window: int | None = CONTEXT_WINDOW,
                   n: int = 50_000, seed: int = 0, batch: int = 8192) -> dict:
    """Standardisation statistics from TRAINING flows only, computed with the same
    batched feature code training uses.  Context statistics are over *measured*
    values only -- averaging in the zeros of unmeasured fields would drag the mean
    toward zero in proportion to how often a field is missing."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(idx, size=min(n, idx.size), replace=False)
    tk_s = tk_ss = tk_n = 0.0
    cx_s = cx_ss = cx_n = 0.0
    st = []
    for a in range(0, idx.size, batch):
        b = data.fetch(idx[a:a + batch], "cpu")
        v = valid_mask(b["lengths"], b["dt"].shape[1]).double().unsqueeze(-1)
        tok = batch_tokens(b["dt"], b["direction"], b["size"], b["lengths"]).double()
        tk_s = tk_s + (tok * v).sum((0, 1)); tk_ss = tk_ss + (tok * tok * v).sum((0, 1))
        tk_n = tk_n + v.sum()
        c, m = batch_context(b["dt"].double(), b["direction"], b["size"], b["lengths"], ctx_window)
        c = transform_context(c)
        cx_s = cx_s + (c * m).sum(0); cx_ss = cx_ss + (c * c * m).sum(0); cx_n = cx_n + m.sum(0)
        if "stats" in b:
            st.append(b["stats"].numpy())
    tm = tk_s / tk_n
    cm = cx_s / cx_n.clamp(min=1)
    norm = {
        "tok_mean": tm.float().numpy(),
        "tok_std": ((tk_ss / tk_n - tm * tm).clamp(min=0).sqrt() + 1e-6).float().numpy(),
        "ctx_mean": cm.float().numpy(),
        "ctx_std": ((cx_ss / cx_n.clamp(min=1) - cm * cm).clamp(min=0).sqrt() + 1e-6).float().numpy(),
        "ctx_window": ctx_window,
    }
    if st:
        s = np.concatenate(st)
        norm["stat_mean"], norm["stat_std"] = s.mean(0), s.std(0) + 1e-6
    return norm


class Featurizer:
    """Raw padded packets -> normalised model inputs, entirely on the device."""

    def __init__(self, norm: dict, device):
        t = lambda k: torch.as_tensor(norm[k], dtype=torch.float32, device=device)
        self.tm, self.ts = t("tok_mean"), t("tok_std")
        self.cm, self.cs = t("ctx_mean"), t("ctx_std")
        self.window = norm.get("ctx_window", CONTEXT_WINDOW)
        self.sm = t("stat_mean") if "stat_mean" in norm else None
        self.ss = t("stat_std") if "stat_std" in norm else None

    def __call__(self, dt, direction, size, lengths, stats=None):
        v = valid_mask(lengths, dt.shape[1]).unsqueeze(-1)
        tok = (batch_tokens(dt, direction, size, lengths) - self.tm) / self.ts * v
        ctx, msk = batch_context(dt, direction, size, lengths, self.window)
        ctx = (transform_context(ctx) - self.cm) / self.cs * msk
        st = None if stats is None or self.sm is None else (stats - self.sm) / self.ss
        return {"tokens": tok, "dt": dt, "lengths": lengths, "ctx": ctx, "mask": msk,
                "stats": st}
