"""Batch samplers.  The balanced one is where the causal assumption lives.

Supervised contrastive learning is only as good as the pairs it is given, and
the invariance this project wants is stated *in the sampling*, not in an extra
loss term:

    positives   same class, DIFFERENT capture condition
    negatives   different class, SAME capture condition

A batch is a full P classes x K conditions block, one flow per cell.  Every
anchor then has K-1 positives that share nothing but the class and P-1
negatives per condition that share nothing but the condition.  On real traffic
the only condition label available for every flow is the hour of capture -- a
real but uncontrolled nuisance (load and path state vary over the day).

Two side effects worth being able to state in an interview:
  * the batch is class-balanced, so the classifier head learns the *balanced*
    posterior p(y|x) under a uniform prior.  `flowprism.eval.metrics.prior_correction`
    adds log(prior) back at inference -- Bayes' rule, one line -- and sweeping
    its strength trades overall accuracy against macro-F1;
  * batch size is FIXED (a missing class x hour cell is filled from the same
    class), because the compiled model is specialised to static shapes and a
    ragged last batch would trigger a recompile.
"""

from __future__ import annotations

import numpy as np


class BalancedBatches:
    def __init__(self, y: np.ndarray, group: np.ndarray, idx: np.ndarray,
                 n_classes: int, n_per_class: int, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.P, self.K = n_classes, n_per_class
        yi, gi = y[idx], group[idx]
        order = np.lexsort((gi, yi))
        s_idx, s_y, s_g = idx[order], yi[order], gi[order]
        self.by_class = {}
        self.cells = {}
        for c in np.unique(s_y):
            if c < 0:
                continue
            m = s_y == c
            self.by_class[int(c)] = s_idx[m]
            gs, starts = np.unique(s_g[m], return_index=True)
            ends = np.append(starts[1:], m.sum())
            for g, a, b in zip(gs, starts, ends):
                self.cells[(int(c), int(g))] = self.by_class[int(c)][a:b]
        self.classes = np.array(sorted(self.by_class))
        self.groups = np.unique(gi)
        self.batch_size = min(self.P, self.classes.size) * self.K

    def sample(self) -> np.ndarray:
        cs = self.rng.choice(self.classes, size=min(self.P, self.classes.size), replace=False)
        gs = self.rng.choice(self.groups, size=min(self.K, self.groups.size), replace=False)
        if gs.size < self.K:
            gs = np.concatenate([gs, self.rng.choice(self.groups, self.K - gs.size)])
        out = np.empty(cs.size * self.K, dtype=np.int64)
        k = 0
        for c in cs:
            pool_c = self.by_class[int(c)]
            for g in gs:
                pool = self.cells.get((int(c), int(g)), pool_c)
                out[k] = pool[self.rng.integers(pool.size)]
                k += 1
        return out


class ShuffledBatches:
    """Ordinary i.i.d. minibatching over epoch permutations (the control arm)."""

    def __init__(self, idx: np.ndarray, batch_size: int, seed: int = 0):
        self.idx, self.batch_size = idx, batch_size
        self.rng = np.random.default_rng(seed)
        self._perm, self._pos = self.rng.permutation(idx), 0

    def sample(self) -> np.ndarray:
        if self._pos + self.batch_size > self._perm.size:
            self._perm, self._pos = self.rng.permutation(self.idx), 0
        b = self._perm[self._pos:self._pos + self.batch_size]
        self._pos += self.batch_size
        return b
