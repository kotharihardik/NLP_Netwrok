"""Few-shot enrollment: adding a class the model has never seen, at inference time.

No retraining -- a new prototype is just the normalised mean of k embedded
flows.  This measures the smallest k at which that prototype starts working.
"""
from __future__ import annotations

import numpy as np


def enroll(z_support: np.ndarray) -> np.ndarray:
    p = z_support.mean(axis=0)
    return p / (np.linalg.norm(p) + 1e-9)


def enrollment_curve(z_novel_pool: np.ndarray, z_known_test: np.ndarray, y_known_test: np.ndarray,
                     known_protos: np.ndarray, ks=(1, 5, 10, 20), n_trials: int = 20,
                     seed: int = 0) -> dict:
    """For each k: draw k support flows, enroll, measure accuracy on a mixed test set
    of the novel class (should now route to it) vs known classes (should not)."""
    rng = np.random.default_rng(seed)
    n_novel_class = known_protos.shape[0]  # the new class gets this index
    out = {}
    for k in ks:
        if k > z_novel_pool.shape[0]:
            continue
        accs = []
        for _ in range(n_trials):
            idx = rng.choice(z_novel_pool.shape[0], size=k, replace=False)
            support = z_novel_pool[idx]
            query_mask = np.ones(z_novel_pool.shape[0], dtype=bool)
            query_mask[idx] = False
            proto_novel = enroll(support)
            all_protos = np.concatenate([known_protos, proto_novel[None]], axis=0)

            # known-class flows must still route correctly
            pred_known = (z_known_test @ all_protos.T).argmax(axis=1)
            acc_known = float((pred_known == y_known_test).mean())
            # held-out novel-class flows must route to the new prototype
            z_novel_query = z_novel_pool[query_mask]
            if z_novel_query.shape[0] == 0:
                continue
            pred_novel = (z_novel_query @ all_protos.T).argmax(axis=1)
            acc_novel = float((pred_novel == n_novel_class).mean())
            accs.append((acc_known, acc_novel, (acc_known + acc_novel) / 2))
        if accs:
            a = np.array(accs)
            out[k] = {"known_acc": float(a[:, 0].mean()), "novel_acc": float(a[:, 1].mean()),
                     "balanced_acc": float(a[:, 2].mean()), "n_trials": len(accs)}
    return out
