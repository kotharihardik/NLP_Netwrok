"""Train/val/test protocols for real traffic.  Splits are protocols, not shuffles.

  random     -- i.i.d. shuffle.  Optimistic: flows from the same user session,
                seconds apart, land on both sides.  Reported only because most
                papers do, so the number is comparable.
  temporal   -- cut by capture time; test flows happen strictly later than
                anything trained on.  Captures real drift (service mix, load).
  purged     -- temporal, plus leakage control borrowed from time-series ML
                (Lopez de Prado's purging and embargo): a flow is assigned to a
                split only if its WHOLE lifetime [start, start+duration] lies
                inside that split's window, and consecutive windows are
                separated by `gap_s` of discarded traffic.  Without this, a flow
                that starts before the cut and ends after it is "training data"
                that overlaps the test period, and a user session straddling the
                cut contributes near-duplicate flows to both sides.
  device     -- (MIRAGE) train on one phone, test on the other: a different
                radio, TCP stack and capture clock.

`hold_out_classes` removes whole classes from training for the open-set and
few-shot experiments -- the model must never see them, not even in validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Split:
    name: str
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    note: str = ""
    dropped: int = 0
    novel: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def summary(self) -> str:
        s = (f"{self.name}: train={self.train.size:,} val={self.val.size:,} "
             f"test={self.test.size:,}")
        if self.dropped:
            s += f" dropped={self.dropped:,}"
        if self.novel.size:
            s += f" novel={self.novel.size:,}"
        return s + (f"  ({self.note})" if self.note else "")


def random_split(n: int, seed: int = 0, fracs=(0.70, 0.15)) -> Split:
    idx = np.random.default_rng(seed).permutation(n)
    a, b = int(fracs[0] * n), int((fracs[0] + fracs[1]) * n)
    return Split("random", idx[:a], idx[a:b], idx[b:], "i.i.d. -- optimistic, for comparison")


def temporal_split(t_first: np.ndarray, duration: np.ndarray | None = None,
                   gap_s: float = 0.0, fracs=(0.70, 0.15)) -> Split:
    """Cut by start time at the 70% / 85% quantiles.

    With `duration` and `gap_s` this is the purged split: whole-lifetime
    containment plus a `gap_s`-wide no-man's-land around each cut.
    """
    t = np.asarray(t_first, dtype=np.float64)
    end = t + (np.asarray(duration, dtype=np.float64) if duration is not None else 0.0)
    c1, c2 = np.quantile(t, [fracs[0], fracs[0] + fracs[1]])
    h = gap_s / 2.0
    tr = np.flatnonzero(end < c1 - h) if (duration is not None or gap_s) else np.flatnonzero(t < c1)
    va = (np.flatnonzero((t >= c1 + h) & (end < c2 - h)) if (duration is not None or gap_s)
          else np.flatnonzero((t >= c1) & (t < c2)))
    te = np.flatnonzero(t >= c2 + h)
    purged = duration is not None or gap_s > 0
    name = "purged" if purged else "temporal"
    note = (f"whole-lifetime containment, {gap_s/60:.0f} min embargo at each cut"
            if purged else "test flows start strictly after every training flow")
    return Split(name, tr, va, te, note, dropped=int(t.size - tr.size - va.size - te.size))


def device_split(device: np.ndarray, seed: int = 0, val_frac: float = 0.15) -> Split:
    """Hold out one capture device entirely.

    With two devices this is train-on-one / test-on-the-other.  Validation
    must then come from the TRAINING device, so it does not measure
    cross-device generalisation -- only test does, and the val-test gap is
    itself a result.
    """
    dev = np.asarray(device)
    uniq = np.unique(dev)
    if uniq.size < 2:
        raise ValueError(f"device split needs >= 2 devices, found {uniq.size}")
    rng = np.random.default_rng(seed)
    held = uniq[rng.integers(uniq.size)]
    test = np.flatnonzero(dev == held)
    rest = rng.permutation(np.flatnonzero(dev != held))
    cut = int((1 - val_frac) * rest.size)
    return Split("device", rest[:cut], rest[cut:], test,
                 f"device {held!r} held out entirely")


def hold_out_classes(split: Split, y: np.ndarray, held: list[int]) -> Split:
    """Remove `held` classes from train/val/test; their test flows become `novel`."""
    h = np.isin(y, held)
    return Split(split.name + "+openset", split.train[~h[split.train]], split.val[~h[split.val]],
                 split.test[~h[split.test]], split.note + f"; classes {held} never trained on",
                 split.dropped, novel=split.test[h[split.test]])
