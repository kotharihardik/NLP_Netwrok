"""Do the tree baselines survive network impairment?  (MIRAGE)

On clean full flows a tuned GBDT / random forest matches FlowPrism.  The
project's thesis is that the *network path* rewrites timing, so the fair
follow-up is to impair the test flows with the same operators and severities
used for FlowPrism's robustness curves (`flowprism.eval.robustness`) and
re-derive the trees' features from the impaired packets.

MIRAGE is used because every tree feature (21 statistics + the flattened
sequence) is computed from the observed packets, so impairment propagates to
all of them consistently.  (CESNET's whole-flow histograms cannot be
recomputed from 30 packets.)

    python scripts/tree_robustness.py              # trees trained on clean flows
    python scripts/tree_robustness.py --augment    # trees trained with the SAME channel
                                                   # augmentation FlowPrism uses (fair test)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import features  # noqa: E402
from train import build_split  # noqa: E402

from flowprism.data.packed import PackedFlows  # noqa: E402
from flowprism.eval.metrics import accuracy  # noqa: E402
from flowprism.eval.robustness import PERTURBATIONS, perturbation  # noqa: E402
from flowprism.train.augment import augment  # noqa: E402


class _View:
    """PackedFlows-like view over impaired arrays, so `features` works unchanged."""

    def __init__(self, dt, d, s, ln, max_len):
        self.dt, self.direction, self.size, self.lengths = dt, d, s, ln
        self.max_len, self.stats = max_len, None


def impaired(data, idx, kind, level, seed=0):
    torch.manual_seed(seed)
    b = data.fetch(idx, "cpu")
    dt, d, s, ln = perturbation(kind, level)(b["dt"], b["direction"], b["size"], b["lengths"])
    return _View(dt.numpy(), d.numpy().astype(np.int8), s.numpy().astype(np.int16),
                 ln.numpy(), data.max_len)


def augmented_features(data, idx, copies=2, seed=0):
    """Clean training flows plus `copies` channel-augmented versions of each."""
    torch.manual_seed(seed)
    X = [features(data, idx, "stats+seq")]
    for _ in range(copies):
        b = data.fetch(idx, "cpu")
        dt, d, s, ln = augment(b["dt"], b["direction"], b["size"], b["lengths"], strength=1.0)
        v = _View(dt.numpy(), d.numpy().astype(np.int8), s.numpy().astype(np.int16),
                  ln.numpy(), data.max_len)
        X.append(features(v, np.arange(idx.size), "stats+seq"))
    return np.concatenate(X), np.tile(data.y[idx], copies + 1)


def main():
    aug = "--augment" in sys.argv
    data = PackedFlows("artifacts/real/flows_mirage.npz", max_len=32)
    sp = build_split(data, "device", 0, 0)
    rng = np.random.default_rng(0)
    test = np.sort(rng.choice(sp.test, 40_000, replace=False))   # same size as FlowPrism's curves
    if aug:
        Xtr, ytr = augmented_features(data, sp.train)
    else:
        Xtr, ytr = features(data, sp.train, "stats+seq"), data.y[sp.train]
    models = {
        "random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                                random_state=0),
        "GBDT (tuned)": HistGradientBoostingClassifier(
            max_iter=1500, learning_rate=0.05, max_leaf_nodes=127, l2_regularization=1.0,
            early_stopping=True, n_iter_no_change=40, validation_fraction=0.1, random_state=0),
    }
    out = {}
    for name, clf in models.items():
        t0 = time.time()
        name = name + (" + aug" if aug else "")
        clf.fit(Xtr, ytr)
        out[name] = {}
        for kind, levels in PERTURBATIONS.items():
            out[name][kind] = {}
            for lv in levels:
                v = impaired(data, test, kind, lv)
                Xte = features(v, np.arange(test.size), "stats+seq")
                out[name][kind][str(lv)] = accuracy(data.y[test], clf.predict(Xte))
            print(f"  {name:14s} {kind:7s}: " + " ".join(f"{k}:{x:.3f}" for k, x in out[name][kind].items()),
                  flush=True)
        print(f"  ({name}: {time.time() - t0:.0f}s)", flush=True)
    path = Path("artifacts/runs/mirage/tree_robustness.json")
    prev = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**prev, **out}, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
