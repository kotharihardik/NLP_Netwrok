"""Dataset, splits, and the batch sampler that carries the causal assumption.

The sampler is the interesting part.  Supervised contrastive learning is only
as good as the pairs it is given, and the invariance this project wants is
stated *in the sampling*, not in an extra loss term:

    positives  same application, DIFFERENT network condition
    negatives  different application, SAME network condition

A batch is therefore built as a full application x condition block -- P apps by
K conditions, one flow from each cell.  Every anchor then has K-1 positives that
share nothing but the application, and P-1 negatives per condition that share
nothing but the path.  Encoding the assumption here rather than in an adversarial
penalty costs no hyperparameter and cannot destabilise training.

Splits are protocols, not shuffles.  `random` is included only so the number is
comparable to published work that uses it; the honest ones hold out whole
conditions or whole sessions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from ..features.extract import MTU
from .augment import augment


def tokens_from_raw(dt: np.ndarray, direction: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Same definition as features.extract -- kept in sync by tests/test_features.py."""
    dtf = dt.astype(np.float32)
    t = np.cumsum(dtf, dtype=np.float64)
    d = direction.astype(np.float32)
    sz = size.astype(np.float32)
    sn = np.clip(sz / MTU, 0.0, 1.5)
    return np.stack([sn, d, sn * d, np.log1p(dtf * 1e3), np.log1p(t),
                     (sz < 100).astype(np.float32),
                     (sz > 1400).astype(np.float32)], axis=1).astype(np.float32)


@dataclass
class Split:
    name: str
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    note: str = ""


class FlowDataset(Dataset):
    def __init__(self, npz_path, indices=None, max_len=512, augment_strength=0.0,
                 enabled_augs=None, seed=0, normaliser=None, classes=None):
        z = np.load(npz_path, allow_pickle=True)
        self.z = {k: z[k] for k in z.files}
        self.offsets = self.z["offsets"]
        n = self.z["context"].shape[0]
        self.idx = np.arange(n) if indices is None else np.asarray(indices)
        self.max_len = max_len
        self.aug = augment_strength
        self.enabled_augs = enabled_augs
        self.rng = np.random.default_rng(seed)
        self.normaliser = normaliser
        # default classes come from the flows THIS dataset actually selects
        # (self.idx), not the raw whole-file array -- a held-out class (e.g.
        # xr_stream) must never appear here for a training/eval split that
        # excluded it, or a name list and a classifier head sized for fewer
        # classes can silently disagree (harmless only by alphabetical
        # coincidence when the extra class happens to sort last).
        self.classes = classes if classes is not None else sorted(set(self.z["app"][self.idx].tolist()))
        # Aggregate flow statistics, when the corpus carries them. Corpora built
        # before the statistics stream existed simply have no "stats" key, and
        # a zero-width array keeps them loadable and the encoder single-stream.
        self.stats = self.z.get("stats")
        self.n_stats = 0 if self.stats is None else int(self.stats.shape[1])
        self.cls_index = {c: i for i, c in enumerate(self.classes)}

    # -- metadata --------------------------------------------------------
    def app(self, i):  return str(self.z["app"][i])
    def cid(self, i):  return int(self.z["cid"][i])
    def qos(self, i):  return str(self.z["qos"][i])
    def label(self, i): return self.cls_index.get(self.app(i), -1)

    def raw(self, i):
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return (self.z["dt"][a:b], self.z["direction"][a:b], self.z["size"][a:b])

    def __len__(self):
        return self.idx.size

    def __getitem__(self, k):
        i = int(self.idx[k])
        dt, direction, size = self.raw(i)
        if self.aug > 0:
            dt, direction, size = augment(
                dt, direction, size, self.rng, self.aug,
                self.enabled_augs if self.enabled_augs is not None else
                ("queueing", "jitter", "loss", "rate", "crop"))
        dt, direction, size = dt[: self.max_len], direction[: self.max_len], size[: self.max_len]
        tok = tokens_from_raw(dt, direction, size)
        ctx = self.z["context"][i].copy()
        msk = self.z["mask"][i].copy()
        st = (self.stats[i].copy() if self.stats is not None
              else np.zeros(0, dtype=np.float32))
        if self.normaliser is not None:
            tok = (tok - self.normaliser["tok_mean"]) / self.normaliser["tok_std"]
            ctx = ((ctx - self.normaliser["ctx_mean"]) / self.normaliser["ctx_std"]) * msk
            if self.stats is not None and "stat_mean" in self.normaliser:
                st = (st - self.normaliser["stat_mean"]) / self.normaliser["stat_std"]
        return {
            "stats": torch.from_numpy(st.astype(np.float32)),
            "tokens": torch.from_numpy(np.ascontiguousarray(tok, dtype=np.float32)),
            "dt": torch.from_numpy(np.ascontiguousarray(dt, dtype=np.float32)),
            "context": torch.from_numpy(ctx.astype(np.float32)),
            "mask": torch.from_numpy(msk.astype(np.float32)),
            "y": self.label(i),
            "cid": self.cid(i),
            "index": i,
        }


def collate(batch):
    L = max(b["tokens"].shape[0] for b in batch)
    B = len(batch)
    F = batch[0]["tokens"].shape[1]
    tok = torch.zeros(B, L, F)
    dt = torch.zeros(B, L)
    lengths = torch.zeros(B, dtype=torch.long)
    for i, b in enumerate(batch):
        n = b["tokens"].shape[0]
        tok[i, :n] = b["tokens"]
        dt[i, :n] = b["dt"]
        lengths[i] = n
    return {
        "tokens": tok, "dt": dt, "lengths": lengths,
        "context": torch.stack([b["context"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "stats": torch.stack([b["stats"] for b in batch]),
        "y": torch.tensor([b["y"] for b in batch], dtype=torch.long),
        "cid": torch.tensor([b["cid"] for b in batch], dtype=torch.long),
        "index": torch.tensor([b["index"] for b in batch], dtype=torch.long),
    }


class ConditionBalancedSampler(torch.utils.data.Sampler):
    """Yields batches that are a full apps x conditions block.

    This is where the invariance assumption lives.  With P apps and K conditions
    per batch, each anchor sees K-1 positives that differ only in the path and
    (P-1) negatives per condition that differ only in the application.
    """

    def __init__(self, ds: FlowDataset, n_apps=6, n_conds=5, n_batches=200, seed=0):
        self.ds, self.P, self.K, self.n_batches = ds, n_apps, n_conds, n_batches
        self.rng = np.random.default_rng(seed)
        self.cells: dict[tuple[str, int], list[int]] = {}
        for k in range(len(ds)):
            i = int(ds.idx[k])
            self.cells.setdefault((ds.app(i), ds.cid(i)), []).append(k)
        self.apps = sorted({a for a, _ in self.cells})
        self.conds = sorted({c for _, c in self.cells})

    def __iter__(self):
        for _ in range(self.n_batches):
            apps = self.rng.choice(self.apps, size=min(self.P, len(self.apps)), replace=False)
            conds = self.rng.choice(self.conds, size=min(self.K, len(self.conds)), replace=False)
            batch = []
            for a in apps:
                for c in conds:
                    pool = self.cells.get((a, int(c)))
                    if pool:
                        batch.append(int(self.rng.choice(pool)))
            if len(batch) >= 4:
                yield batch

    def __len__(self):
        return self.n_batches


# ------------------------------------------------------------------ splits

def make_splits(npz_path, protocol="condition", seed=0, held_out_classes=None):
    from ..sim.apps import NOVEL_CLASSES
    held_out_classes = NOVEL_CLASSES if held_out_classes is None else held_out_classes
    z = np.load(npz_path, allow_pickle=True)
    app, cid, sd = z["app"], z["cid"], z["seed"]
    n = app.shape[0]
    known = ~np.isin(app, list(held_out_classes))
    rng = np.random.default_rng(seed)

    if protocol == "random":
        idx = np.flatnonzero(known)
        rng.shuffle(idx)
        a, b = int(0.7 * idx.size), int(0.85 * idx.size)
        return Split("random", idx[:a], idx[a:b], idx[b:],
                     "leaky by construction; reported only for comparability")

    if protocol == "session":
        # a "session" is one simulation seed: no flow from a session appears in
        # two splits, which is the analogue of a temporal or capture-session split
        seeds = np.unique(sd)
        rng.shuffle(seeds)
        a, b = int(0.7 * seeds.size), int(0.85 * seeds.size)
        tr, va, te = seeds[:a], seeds[a:b], seeds[b:]
        pick = lambda s: np.flatnonzero(known & np.isin(sd, s))
        return Split("session", pick(tr), pick(va), pick(te),
                     "session-disjoint: no simulation seed spans two splits")

    if protocol == "condition":
        # leave whole network conditions out -- the core experiment
        conds = np.unique(cid)
        rng.shuffle(conds)
        te = conds[:4]
        va = conds[4:6]
        tr = conds[6:]
        pick = lambda c: np.flatnonzero(known & np.isin(cid, c))
        return Split("condition", pick(tr), pick(va), pick(te),
                     f"test conditions {sorted(te.tolist())} never seen in training")

    raise ValueError(f"unknown protocol {protocol!r}")


def open_set_indices(npz_path, held_out_classes=None):
    from ..sim.apps import NOVEL_CLASSES
    held_out_classes = NOVEL_CLASSES if held_out_classes is None else held_out_classes
    z = np.load(npz_path, allow_pickle=True)
    return np.flatnonzero(np.isin(z["app"], list(held_out_classes)))


class RandomBatchSampler(torch.utils.data.Sampler):
    """Control for ConditionBalancedSampler: batches drawn without regard to
    condition or application balance -- ordinary i.i.d. minibatching."""

    def __init__(self, ds: FlowDataset, batch_size=30, n_batches=200, seed=0):
        self.ds, self.batch_size, self.n_batches = ds, batch_size, n_batches
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        n = len(self.ds)
        for _ in range(self.n_batches):
            yield self.rng.choice(n, size=min(self.batch_size, n), replace=False).tolist()

    def __len__(self):
        return self.n_batches
